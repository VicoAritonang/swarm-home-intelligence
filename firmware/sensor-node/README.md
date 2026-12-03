# Sensor node firmware (ESP32-S3, ESP-IDF v5.x)

Status in this repo:

| Part | State |
|---|---|
| `main/ml/presence.hpp` — M1 baseline fusion | **Done, host-tested**: identical to `homeswarm/core/estimators.py` (`test/host_test.cpp` vs. `test/golden_presence.csv`, 500 vectors, 0 mismatches) |
| `main/main.cpp` — tasks, minute loop, MQTT publish | Skeleton; needs hardware bring-up |
| Sensor drivers (LD2410, SHT31, VEML7700, PIR, I2S mic) | TODO (hardware) |
| TFLM M2-S int8 + last-layer fine-tune | Numerics defined in `homeswarm/perception/export.py`; `.tflite` export TODO |

Until the boards arrive, the Docker sandbox runs `homeswarm/sandbox/sensor_node.py`, the same
logic in Python (one container per node).

```bash
# host test (any C++17 compiler)
python scripts/firmware_golden.py
g++ -std=c++17 -O2 -static -Imain test/host_test.cpp -o host_test && ./host_test test/golden_presence.csv
# device build
idf.py set-target esp32s3 && idf.py build flash monitor
```
