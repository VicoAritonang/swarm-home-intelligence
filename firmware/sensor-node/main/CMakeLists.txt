idf_component_register(SRCS "main.cpp"
                       INCLUDE_DIRS "." "ml"
                       REQUIRES mqtt esp_wifi nvs_flash driver esp_timer)
