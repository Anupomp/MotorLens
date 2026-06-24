# MotorLens EDA: 4 ggplot2 visualizations from the cleaned dataset.
# Run after pipeline.py:  Rscript analysis.R
# Outputs PNGs to plots/

library(readr)
library(dplyr)
library(ggplot2)

dir.create("plots", showWarnings = FALSE)

cars <- read_csv("data/cars_clean.csv", show_col_types = FALSE)

theme_motorlens <- theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"),
        legend.position = "bottom")

# keep charts readable: top 10 brands by listing count
top_brands <- cars |>
  count(make, sort = TRUE) |>
  slice_head(n = 10) |>
  pull(make)

cars_top <- cars |> filter(make %in% top_brands)

# 1. Price distribution by brand (boxplot)
p1 <- ggplot(cars_top, aes(x = reorder(make, price, FUN = median), y = price)) +
  geom_boxplot(fill = "#6C5CE7", alpha = 0.7, outlier.alpha = 0.2) +
  coord_flip() +
  scale_y_continuous(labels = scales::dollar) +
  labs(title = "Price Distribution by Brand",
       subtitle = "Top 10 brands by listing count",
       x = NULL, y = "Price") +
  theme_motorlens
ggsave("plots/1_price_by_brand.png", p1, width = 9, height = 6, dpi = 150)

# 2. Depreciation curve: average price by car age
p2 <- cars |>
  filter(car_age <= 25) |>
  group_by(car_age) |>
  summarise(avg_price = mean(price), n = n(), .groups = "drop") |>
  ggplot(aes(x = car_age, y = avg_price)) +
  geom_line(color = "#6C5CE7", linewidth = 1.2) +
  geom_point(aes(size = n), color = "#6C5CE7", alpha = 0.6) +
  scale_y_continuous(labels = scales::dollar) +
  labs(title = "Depreciation Curve",
       subtitle = "Average listing price by vehicle age",
       x = "Car age (years)", y = "Average price", size = "Listings") +
  theme_motorlens
ggsave("plots/2_depreciation_curve.png", p2, width = 9, height = 6, dpi = 150)

# 3. Mileage vs price scatter with regression line
p3 <- ggplot(slice_sample(cars, n = min(5000, nrow(cars))),
             aes(x = mileage, y = price)) +
  geom_point(alpha = 0.15, color = "#2D3436") +
  geom_smooth(method = "lm", color = "#6C5CE7", fill = "#A29BFE") +
  scale_x_continuous(labels = scales::comma) +
  scale_y_continuous(labels = scales::dollar) +
  labs(title = "Mileage vs Price",
       subtitle = "Linear fit with 95% confidence band",
       x = "Mileage", y = "Price") +
  theme_motorlens
ggsave("plots/3_mileage_vs_price.png", p3, width = 9, height = 6, dpi = 150)

# 4. Average price heatmap: brand vs transmission
p4 <- cars_top |>
  group_by(make, transmission) |>
  summarise(avg_price = mean(price), .groups = "drop") |>
  ggplot(aes(x = transmission, y = reorder(make, avg_price), fill = avg_price)) +
  geom_tile(color = "white", linewidth = 0.4) +
  geom_text(aes(label = scales::dollar(avg_price, accuracy = 1)),
            color = "white", size = 3.2, fontface = "bold") +
  scale_fill_gradient(low = "#A29BFE", high = "#341F97", labels = scales::dollar) +
  labs(title = "Average Price: Brand vs Transmission",
       x = "Transmission", y = NULL, fill = "Avg price") +
  theme_motorlens
ggsave("plots/4_price_heatmap.png", p4, width = 9, height = 6, dpi = 150)

cat("Saved 4 plots to plots/\n")
