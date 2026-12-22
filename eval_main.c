// eval_main.c - on-device evaluation server for the exported C model.
// The PC (eval_on_device.py) sends test windows over Wi-Fi (TCP), the ESP32 runs the model on each one
// and returns the probability and the inference time. Use it instead of the other app_main files.
//
// Protocol (all little-endian):
//   on connect, ESP32 -> PC : uint32 magic 0x45564131, uint32 window, uint32 channels, float threshold
//   PC -> ESP32, per window : uint32 index, float x[window*channels]   (row-major, RAW g and deg/s)
//   ESP32 -> PC, per window : uint32 index, float probability, uint32 inference_us
// The windows must already be in the frame the model was trained in (no axis remap is applied here).

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "nvs_flash.h"
#include "lwip/sockets.h"
#include "model_if.h"

#define WIFI_SSID "ESP32_FALL_DETECT"
#define WIFI_PASS "12345678"
#define TCP_PORT  3334
#define MAGIC     0x45564131u
#define MAX_FLOATS 2048

static void wifi_init_softap(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ESP_ERROR_CHECK(nvs_flash_init());
    } else {
        ESP_ERROR_CHECK(ret);
    }
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_ap();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    wifi_config_t wifi_config = {
        .ap = {
            .ssid = WIFI_SSID,
            .password = WIFI_PASS,
            .ssid_len = sizeof(WIFI_SSID) - 1,
            .channel = 1,
            .max_connection = 2,
            .authmode = WIFI_AUTH_WPA2_PSK,
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_ps(WIFI_PS_NONE);
    printf("# Wi-Fi started, SSID %s, address 192.168.4.1 port %d\n", WIFI_SSID, TCP_PORT);
}

static bool recv_all(int s, void *dst, size_t n)
{
    uint8_t *p = (uint8_t *)dst;
    while (n > 0) {
        int r = recv(s, p, n, 0);
        if (r <= 0) return false;
        p += r;
        n -= (size_t)r;
    }
    return true;
}

static bool send_all(int s, const void *src, size_t n)
{
    const uint8_t *p = (const uint8_t *)src;
    while (n > 0) {
        int r = send(s, p, n, 0);
        if (r <= 0) return false;
        p += r;
        n -= (size_t)r;
    }
    return true;
}

static void eval_task(void *arg)
{
    const uint32_t win = (uint32_t)model_window(), ch = (uint32_t)model_channels();
    const size_t nf = (size_t)win * ch;
    static float x[MAX_FLOATS];

    int server = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    int reuse = 1;
    setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    struct sockaddr_in addr = {
        .sin_family = AF_INET,
        .sin_port = htons(TCP_PORT),
        .sin_addr.s_addr = htonl(INADDR_ANY),
    };
    if (server < 0 || bind(server, (struct sockaddr *)&addr, sizeof(addr)) < 0 || listen(server, 1) < 0) {
        printf("# ERROR: could not open the TCP server\n");
        vTaskDelete(NULL);
        return;
    }
    printf("# waiting for the PC (window %u x %u, %ld MACs)\n", (unsigned)win, (unsigned)ch, model_macs());

    while (1) {
        int c = accept(server, NULL, NULL);
        if (c < 0) continue;
        int one = 1;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        struct timeval tv = {.tv_sec = 60, .tv_usec = 0};
        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));      // a vanished PC frees the connection

        uint32_t hello[3] = {MAGIC, win, ch};
        float thr = model_threshold();
        if (!send_all(c, hello, sizeof(hello)) || !send_all(c, &thr, sizeof(thr))) { close(c); continue; }
        printf("# PC connected\n");

        uint32_t count = 0;
        while (1) {
            uint32_t idx;
            if (!recv_all(c, &idx, sizeof(idx))) break;
            if (!recv_all(c, x, nf * sizeof(float))) break;

            int64_t t0 = esp_timer_get_time();
            float p = model_predict(x);
            uint32_t us = (uint32_t)(esp_timer_get_time() - t0);

            uint8_t out[12];
            memcpy(out, &idx, 4);
            memcpy(out + 4, &p, 4);
            memcpy(out + 8, &us, 4);
            if (!send_all(c, out, sizeof(out))) break;
            count++;
        }
        close(c);
        printf("# PC disconnected after %u windows\n", (unsigned)count);
    }
}

void app_main(void)
{
    esp_log_level_set("*", ESP_LOG_NONE);
    vTaskDelay(pdMS_TO_TICKS(1000));

    if ((size_t)model_window() * (size_t)model_channels() > MAX_FLOATS) {
        printf("ERROR: the model window does not fit MAX_FLOATS\n");
        return;
    }
    float me; int fl, n;
    int bad = model_selftest(&me, &fl, &n);
    printf("selftest: %d vectors, max |p - expected| = %.2e, flips %d -> %s\n", n, me, fl, bad ? "FAIL" : "PASS");

    wifi_init_softap();
    xTaskCreatePinnedToCore(eval_task, "eval", 8192, NULL, 4, NULL, 1);
}
