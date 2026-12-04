use dashmap::DashMap;
use futures::stream::StreamExt as FuturesStreamExt;
use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use rayon::prelude::*;
use serde::Serialize;
use std::fs::{self as std_fs, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tch::{
    nn,
    nn::{FuncT, ModuleT},
    vision::{imagenet, resnet},
    Device, Kind, TchError, Tensor,
};
use tokio::fs;
use tokio::sync::{mpsc, Semaphore};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt as TokioStreamExt;

const MAX_BATCH_SIZE: usize = 8;
const BATCH_TIMEOUT: Duration = Duration::from_millis(100);
const DEDUP_TTL: Duration = Duration::from_secs(5);

#[derive(Debug, Serialize)]
struct PredictionRecord {
    timestamp_sec: u64,
    file_name: String,
    top_class: String,
    confidence: f64,
}

struct CpuResNetModel {
    _vs: nn::VarStore,
    net: FuncT<'static>,
}

// Безопасно для read-only инференса под tch::no_grad
unsafe impl Sync for CpuResNetModel {}

impl CpuResNetModel {
    fn load(path: &str) -> Result<Self, TchError> {
        let mut vs = nn::VarStore::new(Device::Cpu);
        let net = resnet::resnet18(&vs.root(), 1000);
        vs.load(path)?;
        Ok(Self { _vs: vs, net })
    }

    fn predict_batch(&self, batch: &Tensor) -> Vec<Vec<(f64, String)>> {
        tch::no_grad(|| {
            let outputs = self.net.forward_t(batch, false).softmax(-1, Kind::Float);
            let batch_size = batch.size()[0];

            (0..batch_size)
                .map(|i| {
                    let single_output = outputs.get(i);
                    imagenet::top(&single_output, 1)
                })
                .collect()
        })
    }
}

struct ResultWriters {
    jsonl_writer: BufWriter<File>,
    csv_writer: csv::Writer<File>,
}

impl ResultWriters {
    fn new(jsonl_path: &str, csv_path: &str) -> std::io::Result<Self> {
        let jsonl_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(jsonl_path)?;

        let csv_exists = Path::new(csv_path).exists();
        let csv_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(csv_path)?;

        let mut csv_writer = csv::WriterBuilder::new()
            .has_headers(!csv_exists)
            .from_writer(csv_file);
        csv_writer.flush()?;

        Ok(Self {
            jsonl_writer: BufWriter::new(jsonl_file),
            csv_writer,
        })
    }

    fn write_batch(&mut self, records: &[PredictionRecord], json_lines: &[String]) {
        for line in json_lines {
            if let Err(e) = writeln!(self.jsonl_writer, "{}", line) {
                eprintln!("Ошибка записи в JSONL: {}", e);
            }
        }
        let _ = self.jsonl_writer.flush();

        for record in records {
            if let Err(e) = self.csv_writer.serialize(record) {
                eprintln!("Ошибка записи в CSV: {}", e);
            }
        }
        let _ = self.csv_writer.flush();
    }
}

fn is_image_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png"))
        .unwrap_or(false)
}

fn should_process_path(seen: &DashMap<PathBuf, Instant>, path: &Path) -> bool {
    let now = Instant::now();

    if seen.len() > 2048 {
        seen.retain(|_, &mut last_seen| now.duration_since(last_seen) < DEDUP_TTL);
    }

    if let Some(mut entry) = seen.get_mut(path) {
        if now.duration_since(*entry) < DEDUP_TTL {
            return false;
        }
        *entry = now;
        return true;
    }

    seen.insert(path.to_path_buf(), now);
    true
}

fn archive_file(src: &Path, archive_dir: &Path, timestamp_sec: u64) -> std::io::Result<()> {
    let file_name = match src.file_name() {
        Some(name) => name,
        None => return Ok(()),
    };

    let mut dest = archive_dir.join(file_name);

    if dest.exists() {
        let new_name = format!("{}_{}", timestamp_sec, file_name.to_string_lossy());
        dest = archive_dir.join(new_name);
    }

    if std_fs::rename(src, &dest).is_err() {
        std_fs::copy(src, &dest)?;
        std_fs::remove_file(src)?;
    }

    Ok(())
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm =
            signal(SignalKind::terminate()).expect("Не удалось подписаться на SIGTERM");

        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!("\n[Shutdown] Получен сигнал SIGINT (Ctrl+C).");
            }
            _ = sigterm.recv() => {
                println!("\n[Shutdown] Получен системный сигнал SIGTERM (systemd/Docker).");
            }
        }
    }

    #[cfg(not(unix))]
    {
        if tokio::signal::ctrl_c().await.is_ok() {
            println!("\n[Shutdown] Получен сигнал Ctrl+C.");
        }
    }
}

async fn watch_directory(
    dir: &Path,
) -> notify::Result<(RecommendedWatcher, mpsc::Sender<PathBuf>, ReceiverStream<PathBuf>)> {
    let (tx, rx) = mpsc::channel(256);
    let seen = Arc::new(DashMap::<PathBuf, Instant>::new());

    if let Ok(mut entries) = fs::read_dir(dir).await {
        while let Ok(Some(entry)) = entries.next_entry().await {
            let path = entry.path();
            if path.is_file() && is_image_file(&path) && should_process_path(&seen, &path) {
                let _ = tx.send(path).await;
            }
        }
    }

    let tx_watcher = tx.clone();
    let seen_watcher = Arc::clone(&seen);

    let mut watcher = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
        if let Ok(event) = res {
            if matches!(event.kind, EventKind::Create(_) | EventKind::Modify(_)) {
                for path in event.paths {
                    if is_image_file(&path) && should_process_path(&seen_watcher, &path) {
                        let _ = tx_watcher.blocking_send(path);
                    }
                }
            }
        }
    })?;

    watcher.watch(dir, RecursiveMode::NonRecursive)?;
    Ok((watcher, tx, ReceiverStream::new(rx)))
}

async fn load_and_preprocess_image(path: PathBuf) -> Result<(PathBuf, Tensor), String> {
    tokio::time::sleep(Duration::from_millis(50)).await;

    tokio::task::spawn_blocking(move || {
        if !path.is_file() {
            return Err(format!("Файл уже перемещен или недоступен: {:?}", path));
        }

        let tensor = imagenet::load_image_and_resize224(&path)
            .map_err(|e| format!("Ошибка декодирования {:?}: {}", path, e))?;

        if tensor.size() != [3, 224, 224] {
            return Err(format!("Неверная форма тензора для {:?}", path));
        }

        Ok((path, tensor))
    })
    .await
    .map_err(|e| format!("Сбой потока чтения: {}", e))?
}

#[tokio::main]
async fn main() {
    tch::set_num_threads(1);

    let watch_dir = Path::new("./images");
    let archive_dir = Arc::new(watch_dir.join("processed"));

    fs::create_dir_all(&*archive_dir)
        .await
        .expect("Не удалось создать директории ./images и ./images/processed");

    let model = match CpuResNetModel::load("model.pt") {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("Ошибка загрузки модели: {}", e);
            return;
        }
    };

    let writers = Arc::new(Mutex::new(
        ResultWriters::new("predictions.jsonl", "predictions.csv")
            .expect("Не удалось открыть файлы отчетов"),
    ));

    let (watcher, tx, file_stream) = watch_directory(watch_dir)
        .await
        .expect("Не удалось запустить мониторинг директории");

    tokio::spawn(async move {
        let _watcher = watcher;
        let _tx = tx;

        wait_for_shutdown_signal().await;
        println!("[Shutdown] Прием новых файлов остановлен. Дорабатываем остаток очереди...");
    });

    println!(
        "Сервис запущен. Мониторинг: '{}', архив: '{}'",
        watch_dir.display(),
        archive_dir.display()
    );

    let concurrency_limit = 4;
    let semaphore = Arc::new(Semaphore::new(concurrency_limit));

    let loaded_stream = TokioStreamExt::map(file_stream, load_and_preprocess_image);
    let buffered_stream = FuturesStreamExt::buffer_unordered(loaded_stream, 8);
    let valid_stream = FuturesStreamExt::filter_map(buffered_stream, |res| async move {
        match res {
            Ok(item) => Some(item),
            Err(err) => {
                eprintln!("{}", err);
                None
            }
        }
    });

    let batched_stream = TokioStreamExt::chunks_timeout(valid_stream, MAX_BATCH_SIZE, BATCH_TIMEOUT);
    let inference_stream = TokioStreamExt::map(batched_stream, |batch_items| {
        let model = Arc::clone(&model);
        let semaphore = Arc::clone(&semaphore);
        let writers = Arc::clone(&writers);
        let archive_dir = Arc::clone(&archive_dir);

        async move {
            let _permit = semaphore.acquire().await.unwrap();

            tokio::task::spawn_blocking(move || {
                let (paths, tensors): (Vec<PathBuf>, Vec<Tensor>) = batch_items.into_iter().unzip();
                let batch_tensor = Tensor::stack(&tensors, 0);
                let predictions = model.predict_batch(&batch_tensor);

                let now_sec = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();

                let processed: Vec<(PathBuf, PredictionRecord, String)> = paths
                    .into_par_iter()
                    .zip(predictions.into_par_iter())
                    .filter_map(|(path, top_classes)| {
                        let (prob, class_name) = top_classes.into_iter().next()?;
                        let record = PredictionRecord {
                            timestamp_sec: now_sec,
                            file_name: path
                                .file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .into_owned(),
                            top_class: class_name,
                            confidence: (prob * 10000.0).round() / 100.0,
                        };
                        let json_line = serde_json::to_string(&record).ok()?;
                        Some((path, record, json_line))
                    })
                    .collect();

                let mut valid_paths: Vec<PathBuf> = Vec::with_capacity(processed.len());
                let mut records: Vec<PredictionRecord> = Vec::with_capacity(processed.len());
                let mut json_lines: Vec<String> = Vec::with_capacity(processed.len());

                for (path, record, json_line) in processed {
                    valid_paths.push(path);
                    records.push(record);
                    json_lines.push(json_line);
                }

                if let Ok(mut w) = writers.lock() {
                    w.write_batch(&records, &json_lines);
                }

                valid_paths.par_iter().for_each(|src_path: &PathBuf| {
                    if let Err(e) = archive_file(src_path, &archive_dir, now_sec) {
                        eprintln!("Не удалось переместить {:?} в архив: {}", src_path, e);
                    }
                });

                println!(
                    "Батч из {} изображений обработан, записан в отчет и перенесен в архив.",
                    records.len()
                );
            })
            .await
        }
    });

    let concurrent_inference = FuturesStreamExt::buffer_unordered(inference_stream, concurrency_limit);

    FuturesStreamExt::for_each(concurrent_inference, |res| async {
        if let Err(e) = res {
            eprintln!("Ошибка выполнения задачи: {}", e);
        }
    })
    .await;

    println!("[Shutdown] Очередь полностью очищена, файлы сохранены. Сервис остановлен.");
}
