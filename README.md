# ResNet CPU Pipeline

Асинхронный сервис инференса ResNet-18 на базе `tch-rs` (libtorch) и `tokio` для работы строго на CPU.

## Сборка и запуск

1. Поместите веса модели `model.pt` в корень проекта.
2. Соберите проект в релизном режиме:
```bash
cargo build --release
```
3. Запустите сервис:
```bash
./target/release/resnet_cpu_pipeline
```
