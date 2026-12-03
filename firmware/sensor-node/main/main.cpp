// HomeSwarm sensor node firmware skeleton (docs/12 §3, docs/16 §7) — ESP-IDF v5.x, C++17.
// Mirrors homeswarm/sandbox/sensor_node.py (the virtual node used in the Docker sandbox).
// Status: structure + M1 fusion (host-tested); drivers/TFLM/MQTT glue need hardware bring-up.
#include <cstdio>
#include <cstring>

#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mqtt_client.h"
#include "presence.hpp"

static const char* TAG = "hs-node";

struct ZoneRaw {           // filled by sensor tasks (sensors/*), consumed once per minute
  bool pir_fired = false;  // AM312 on GPIO interrupt, debounced 2 s
  bool mmw_detect = false; // LD2410 engineering mode over UART1 @ 256000
  float mmw_energy = 0;    // mean gate energy → people estimate
  float temp_c = NAN, rh = NAN, lux = NAN;  // SHT31 (0x44), VEML7700 (0x10)
  bool door = false;       // reed switch
};

static ZoneRaw g_raw;
static float g_presence = 0.3f;
static esp_mqtt_client_handle_t g_mqtt = nullptr;
static uint32_t g_hlc_logical = 0;

// Semantic event, MessagePack (schema v1, homeswarm/core/schemas.py) — ~60–120 bytes.
static size_t encode_event(uint8_t* buf, size_t cap, float presence, const std::array<float, 4>& n) {
  // Minimal msgpack writer kept inline to avoid a dependency; fields match SEMANTIC_EVENT.
  // TODO(hardware): replace snprintf JSON debug payload with the msgpack writer once verified.
  int len = snprintf(reinterpret_cast<char*>(buf), cap,
                     "{\"v\":1,\"k\":\"sem\",\"node\":\"%s\",\"zone\":\"%s\",\"presence_p\":%.3f,"
                     "\"n_est\":[%.3f,%.3f,%.3f,%.3f],\"temp_c\":%.1f,\"lux\":%.0f}",
                     CONFIG_HS_NODE_ID, CONFIG_HS_ZONE, presence, n[0], n[1], n[2], n[3], g_raw.temp_c, g_raw.lux);
  return len > 0 ? size_t(len) : 0;
}

static void minute_task(void*) {
  uint8_t buf[256];
  for (;;) {
    vTaskDelay(pdMS_TO_TICKS(60'000));
    const int64_t t0 = esp_timer_get_time();
    g_presence = hs::presence_update(g_presence, g_raw.pir_fired, g_raw.mmw_detect, true, true, g_raw.door);
    const auto n = hs::n_est(g_presence, g_raw.mmw_energy);
    const int64_t dt_us = esp_timer_get_time() - t0;  // E13 latency measurement point
    size_t len = encode_event(buf, sizeof buf, g_presence, n);
    if (g_mqtt && len) {
      char topic[64];
      snprintf(topic, sizeof topic, "hs/sense/%s/%s/event", CONFIG_HS_ZONE, CONFIG_HS_NODE_ID);
      esp_mqtt_client_publish(g_mqtt, topic, reinterpret_cast<char*>(buf), len, 0, 0);
    }
    ESP_LOGI(TAG, "presence=%.2f m1_us=%lld hlc=%lu", g_presence, dt_us, (unsigned long)++g_hlc_logical);
    g_raw.pir_fired = false;
  }
}

extern "C" void app_main(void) {
  // TODO(hardware): nvs_flash_init(), Wi-Fi STA, esp_mqtt_client_init(broker = compute peer),
  // sensors::start_pir(), sensors::start_ld2410(), sensors::start_i2c_env(), TFLM M2-S interpreter
  // with the int8 model from models/ (arena in PSRAM, docs/16 §7), last-layer fine-tune buffer.
  xTaskCreatePinnedToCore(minute_task, "minute", 4096, nullptr, 5, nullptr, 1);
}
