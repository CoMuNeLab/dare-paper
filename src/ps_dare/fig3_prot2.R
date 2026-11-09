library(ggplot2)
library(dplyr)
library(ggrepel)
library(tidyr)
library(reticulate)

# The fitted models were created in the project's pmdarima environment.
use_condaenv("ps-dare-paper", required = TRUE)

extract_model_pvalues <- function(models) {
    pickle <- import("pickle")
    builtins <- import_builtins()
    numpy <- import("numpy", convert = FALSE)

    extract_one <- function(model_file) {
        stream <- builtins$open(model_file, "rb")
        model <- tryCatch(
            pickle$load(stream),
            finally = stream$close()
        )

        # pmdarima ARIMA objects expose the fitted statsmodels result here.
        result <- model$arima_res_
        parameter_names <- as.character(py_to_r(result$param_names))
        estimates <- as.numeric(py_to_r(numpy$asarray(result$params)))
        pvalues <- as.numeric(py_to_r(numpy$asarray(result$pvalues)))

        tibble(
            parameter = as.character(parameter_names),
            estimate = estimates,
            pvalue = pvalues
        )
    }

    bind_rows(lapply(seq_len(nrow(models)), function(i) {
        model_row <- models[i, , drop = FALSE]
        extracted <- extract_one(model_row$model_file[[1]])

        bind_cols(
            model_row %>%
                select(
                    model_id, dataset_name, testing_end, driver_kind,
                    driver, lag, model_file
                ) %>%
                slice(rep(1, nrow(extracted))),
            extracted
        )
    }))
}

results <- read.csv("/Users/tommasobertola/Git/ps-dare-paper-2/data/output/protocol-2/res_prot2_with_missing.csv")
results %>% colnames()

dataset_labels <- c(
    general_giustiniani = "General - Giustiniani ED",
    general_osa = "General - Sant'Antonio ED",
    general_pediatrico = "General - Pediatric ED",
    hw_giustiniani = "HRI - Giustiniani ED",
    hw_osa = "HRI - Sant'Antonio ED",
    hw_pediatrico = "HRI - Pediatric ED",
    ili_giustiniani = "ILI - Giustiniani ED",
    ili_osa = "ILI - Sant'Antonio ED",
    ili_pediatrico = "ILI - Pediatric ED"
)

driver_kind_labels <- c(
    none = "No driver",
    # forced = "Forced",
    pollution = "Pollution"
    # weather = "Weather"
)

driver_labels <- c(
    abs_hu = "Absolute humidity",
    CO_mean = "CO (mean)",
    CO_peak = "CO (peak)",
    frost = "Frost",
    heating_degree_days = "Heating degree days",
    hu = "Humidity",
    humidex = "Humidex",
    indoor_wet_bulb = "Indoor wet-bulb temperature",
    NO2_mean = "NO2 (mean)",
    NO2_peak = "NO2 (peak)",
    none = "No driver",
    pm10_mean = "PM10 (mean)",
    pm10_peak = "PM10 (peak)",
    `pm2.5_mean` = "PM2.5 (mean)",
    `pm2.5_peak` = "PM2.5 (peak)",
    SO2_mean = "SO2 (mean)",
    SO2_peak = "SO2 (peak)",
    summer_days = "Summer days",
    tropical_night = "Tropical night"
)

lag_labels <- c(
    `0` = "0",
    `0-1` = "0-1",
    `1` = "1"
)

format_mape_axis <- function(x) {
    labels <- formatC(x, format = "f", digits = 2)
    labels <- sub("0+$", "", labels)
    labels <- sub("\\.$", "", labels)
    paste0(labels, "%")
}

# Arrange the nine datasets as a non-repeating 3 x 3 grid: outcome groups are
# labelled once down the left margin and emergency departments once at the top.
add_panel_grid <- function(data) {
    data %>%
        mutate(
            outcome_group = factor(
                sub("_.*$", "", dataset_name),
                levels = c("general", "hw", "ili"),
                labels = c("General", "HRI", "ILI")
            ),
            emergency_department = factor(
                sub("^[^_]+_", "", dataset_name),
                levels = c("giustiniani", "osa", "pediatrico"),
                labels = c("Giustiniani", "Sant'Antonio", "Pediatric")
            )
        )
}

figure_text_size <- 13

figure_theme <- theme_bw(base_size = figure_text_size) +
    theme(
        text = element_text(size = figure_text_size),
        axis.text = element_text(size = figure_text_size),
        legend.position = "bottom",
        legend.text = element_text(size = figure_text_size),
        legend.title = element_text(size = figure_text_size),
        strip.placement = "outside",
        strip.background = element_blank(),
        strip.text.x = element_text(size = figure_text_size, face = "bold"),
        strip.text.y.left = element_text(
            size = figure_text_size, face = "bold", angle = 90
        ),
        panel.spacing.x = grid::unit(0.7, "lines"),
        panel.spacing.y = grid::unit(1.5, "lines")
    )

prot_1_weekly <- results %>%
    filter(model_file != "") %>%
    filter(temporal_aggregation == "weekly") %>%
    # A facet is a single dataset, so only plot one row for each model
    # configuration represented in that panel.
    distinct(dataset_name, lag, subset, driver, .keep_all = TRUE) %>%
    group_by(dataset_name) %>%
    mutate(delta_aic = aic - min(aic, na.rm = TRUE)) %>%
    ungroup() %>%
    add_panel_grid()


prot_1_weekly_baseline <- results %>%
    filter(model_file == "") %>%
    left_join(
        prot_1_weekly %>%
            group_by(dataset_name) %>%
            summarise(
                point_min = min(mape),
                point_max = max(mape),
                x_min = min(delta_aic),
                x_max = max(delta_aic),
                .groups = "drop"
            ),
        by = "dataset_name"
    ) %>%
    filter(!is.na(point_min), !is.na(point_max)) %>%
    filter(temporal_aggregation == "weekly") %>%
    mutate(
        blue_max = if_else(mape >= point_max, Inf, mape),
        red_min = mape,
        x_label = x_min + 0.03 * pmax(x_max - x_min, 1),
        baseline_label = sprintf("%.1f%%", mape)
    ) %>%
    add_panel_grid()


model_pvalues <- bind_rows(
    extract_model_pvalues(prot_1_weekly),
) %>%
    mutate(
        is_driver_parameter = !grepl(
            "^(ar\\.|ma\\.|intercept$|sigma2$)",
            parameter
        ),
        is_significant = is_driver_parameter & pvalue < 0.05
    ) %>%
    arrange(testing_end, dataset_name, model_id, parameter)

significant_models <- model_pvalues %>%
    group_by(model_file) %>%
    summarise(significant = any(is_significant, na.rm = TRUE), .groups = "drop")

prot_1_weekly <- bind_rows(
    prot_1_weekly %>% filter(driver_kind != "none"),
    prot_1_weekly %>%
        filter(driver_kind == "none") %>%
        distinct(dataset_name, aic, mape, driver_kind, .keep_all = TRUE)
) %>%
    left_join(significant_models, by = "model_file") %>%
    mutate(significant = coalesce(significant, FALSE))

ggplot() +
    geom_rect(
        data = prot_1_weekly_baseline,
        aes(xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = blue_max),
        fill = "lightblue",
        alpha = 0.35,
        inherit.aes = FALSE
    ) +
    geom_rect(
        data = prot_1_weekly_baseline %>% filter(mape < point_max),
        aes(xmin = -Inf, xmax = Inf, ymin = red_min, ymax = Inf),
        fill = "lightcoral",
        alpha = 0.25,
        inherit.aes = FALSE
    ) +
    geom_hline(
        data = prot_1_weekly_baseline %>%
            filter(mape <= point_max),
        aes(yintercept = mape),
        color = "black",
        linewidth = 0.5
    ) +
    geom_point(
        data = prot_1_weekly %>% filter(driver_kind == "none"),
        aes(x = delta_aic, y = mape, shape = "none"),
        size = 3.5,
        color = "black",
    ) +
    geom_point(
        data = prot_1_weekly %>% filter(driver_kind != "none"),
        mapping = aes(x = delta_aic, y = mape, color = lag, shape = driver_kind),
        size = 2.5
    ) +
    geom_point(
        data = prot_1_weekly %>% filter(significant),
        mapping = aes(x = delta_aic, y = mape),
        shape = 21,
        fill = NA,
        color = "black",
        size = 4,
        stroke = 0.8,
        inherit.aes = FALSE
    ) +
    geom_text_repel(
        data = prot_1_weekly %>%
            group_by(dataset_name) %>%
            slice_min(mape, n = 1, with_ties = FALSE) %>%
            ungroup(),
        mapping = aes(
            x = delta_aic,
            y = mape,
            label = unname(driver_labels[driver])
        ),
        # fontface = "bold",
        color = "black",
        size = figure_text_size / 2.845276,
        nudge_x = 4,
        hjust = 0,
        direction = "y",
        box.padding = 1,
        point.padding = 0.3,
        min.segment.length = 0,
        segment.color = "black",
        segment.size = 0.4,
        segment.alpha = 1,
        show.legend = FALSE
    ) +
    geom_text(
        data = prot_1_weekly_baseline %>% filter(mape > point_max),
        aes(
            x = x_label,
            label = baseline_label
        ),
        y = Inf,
        vjust = -0.35,
        hjust = 0,
        size = figure_text_size / 2.845276,
        fontface = "bold",
        color = "black",
        show.legend = FALSE,
        inherit.aes = FALSE
    ) +
    geom_label(
        data = prot_1_weekly_baseline %>% filter(mape <= point_max),
        aes(x = x_label, y = mape, label = baseline_label),
        vjust = -0.2,
        hjust = 0,
        size = figure_text_size / 2.845276,
        fontface = "bold",
        color = "black",
        fill = "white",
        label.padding = grid::unit(0.08, "lines"),
        label.r = grid::unit(0.05, "lines"),
        label.size = 0.2,
        show.legend = FALSE,
        inherit.aes = FALSE
    ) +
    ggh4x::facet_grid2(
        rows = vars(outcome_group),
        cols = vars(emergency_department),
        scales = "free",
        axes = "all",
        independent = "all",
        switch = "y"
    ) +
    scale_color_discrete(
        name = "Lag (weeks)",
        breaks = c("0", "0-1", "1"),
        labels = lag_labels,
        guide = guide_legend(order = 2)
    ) +
    scale_shape_manual(
        name = "Driver type",
        values = c(none = 18, pollution = 16),
        breaks = c("none", "pollution"),
        labels = driver_kind_labels,
        guide = guide_legend(order = 1)
    ) +
    scale_y_continuous(labels = format_mape_axis) +
    coord_cartesian(clip = "off") +
    figure_theme +
    labs(
        x = expression(Delta * "AIC"),
        y = "MAPE"
    )


ggsave(
    filename = "graphs/fig3_prot2_weekly.pdf",
    width = 11,
    height = 8.5,
    units = "in",
)




prot_1_weekly %>%
    # Keep the best model for each driver kind, so the no-driver model does
    # not suppress the best model with a driver when it has a lower MAPE.
    group_by(dataset_name, driver_kind) %>%
    slice_min(mape, n = 1, with_ties = FALSE) %>%
    group_by(dataset_name) %>%
    select(dataset_name, lag, driver_kind, driver, aic, mape, ae) %>%
    mutate(delta_aic = aic - min(aic, na.rm = TRUE)) %>%
    bind_rows(
        prot_1_weekly_baseline %>%
            select(dataset_name, lag, driver_kind, driver, aic, mape, ae) %>%
            mutate(delta_aic = NA_real_)
    ) %>%
    arrange(dataset_name, lag, driver_kind) %>%
    write.csv("graphs/fig3_prot2_weekly.csv", row.names = FALSE)


prot_1_monthly <- results %>%
    filter(model_file != "") %>%
    filter(temporal_aggregation == "monthly") %>%
    # A facet is a single dataset, so only plot one row for each model
    # configuration represented in that panel.
    distinct(dataset_name, lag, subset, driver, .keep_all = TRUE) %>%
    group_by(dataset_name) %>%
    mutate(delta_aic = aic - min(aic, na.rm = TRUE)) %>%
    ungroup() %>%
    add_panel_grid()


prot_1_monthly_baseline <- results %>%
    filter(model_file == "") %>%
    left_join(
        prot_1_monthly %>%
            group_by(dataset_name) %>%
            summarise(
                point_min = min(mape),
                point_max = max(mape),
                x_min = min(delta_aic),
                x_max = max(delta_aic),
                .groups = "drop"
            ),
        by = "dataset_name"
    ) %>%
    filter(!is.na(point_min), !is.na(point_max)) %>%
    filter(temporal_aggregation == "monthly") %>%
    mutate(
        blue_max = if_else(mape >= point_max, Inf, mape),
        red_min = mape,
        x_label = x_min + 0.03 * pmax(x_max - x_min, 1),
        baseline_label = sprintf("%.1f%%", mape)
    ) %>%
    add_panel_grid()


model_pvalues_monthly <- extract_model_pvalues(prot_1_monthly) %>%
    mutate(
        is_driver_parameter = !grepl(
            "^(ar\\.|ma\\.|intercept$|sigma2$)",
            parameter
        ),
        is_significant = is_driver_parameter & pvalue < 0.05
    ) %>%
    arrange(testing_end, dataset_name, model_id, parameter)

significant_models_monthly <- model_pvalues_monthly %>%
    group_by(model_file) %>%
    summarise(significant = any(is_significant, na.rm = TRUE), .groups = "drop")

prot_1_monthly <- bind_rows(
    prot_1_monthly %>% filter(driver_kind != "none"),
    prot_1_monthly %>%
        filter(driver_kind == "none") %>%
        distinct(dataset_name, aic, mape, driver_kind, .keep_all = TRUE)
) %>%
    left_join(significant_models_monthly, by = "model_file") %>%
    mutate(significant = coalesce(significant, FALSE))

ggplot() +
    geom_rect(
        data = prot_1_monthly_baseline,
        aes(xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = blue_max),
        fill = "lightblue",
        alpha = 0.35,
        inherit.aes = FALSE
    ) +
    geom_rect(
        data = prot_1_monthly_baseline %>% filter(mape < point_max),
        aes(xmin = -Inf, xmax = Inf, ymin = red_min, ymax = Inf),
        fill = "lightcoral",
        alpha = 0.25,
        inherit.aes = FALSE
    ) +
    geom_hline(
        data = prot_1_monthly_baseline %>%
            filter(mape <= point_max),
        aes(yintercept = mape),
        color = "black",
        linewidth = 0.5
    ) +
    geom_point(
        data = prot_1_monthly %>% filter(driver_kind == "none"),
        aes(x = delta_aic, y = mape, shape = "none"),
        size = 3.5,
        color = "black",
    ) +
    geom_point(
        data = prot_1_monthly %>% filter(driver_kind != "none"),
        mapping = aes(x = delta_aic, y = mape, color = lag, shape = driver_kind),
        size = 2.5
    ) +
    geom_point(
        data = prot_1_monthly %>% filter(significant),
        mapping = aes(x = delta_aic, y = mape),
        shape = 21,
        fill = NA,
        color = "black",
        size = 4,
        stroke = 0.8,
        inherit.aes = FALSE
    ) +
    geom_text_repel(
        data = prot_1_monthly %>%
            group_by(dataset_name) %>%
            slice_min(mape, n = 1, with_ties = FALSE) %>%
            ungroup(),
        mapping = aes(
            x = delta_aic,
            y = mape,
            label = unname(driver_labels[driver])
        ),
        # fontface = "bold",
        color = "black",
        size = figure_text_size / 2.845276,
        nudge_x = 4,
        hjust = 0,
        direction = "y",
        box.padding = 1,
        point.padding = 0.3,
        min.segment.length = 0,
        segment.color = "black",
        segment.size = 0.4,
        segment.alpha = 1,
        show.legend = FALSE
    ) +
    geom_text(
        data = prot_1_monthly_baseline %>% filter(mape > point_max),
        aes(
            x = x_label,
            label = baseline_label
        ),
        y = Inf,
        vjust = -0.35,
        hjust = 0,
        size = figure_text_size / 2.845276,
        fontface = "bold",
        color = "black",
        show.legend = FALSE,
        inherit.aes = FALSE
    ) +
    geom_label(
        data = prot_1_monthly_baseline %>% filter(mape <= point_max),
        aes(x = x_label, y = mape, label = baseline_label),
        vjust = -0.2,
        hjust = 0,
        size = figure_text_size / 2.845276,
        fontface = "bold",
        color = "black",
        fill = "white",
        label.padding = grid::unit(0.08, "lines"),
        label.r = grid::unit(0.05, "lines"),
        label.size = 0.2,
        show.legend = FALSE,
        inherit.aes = FALSE
    ) +
    ggh4x::facet_grid2(
        rows = vars(outcome_group),
        cols = vars(emergency_department),
        scales = "free",
        axes = "all",
        independent = "all",
        switch = "y"
    ) +
    scale_color_discrete(
        name = "Lag (months)",
        breaks = c("0", "0-1", "1"),
        labels = lag_labels,
        guide = guide_legend(order = 2)
    ) +
    scale_shape_manual(
        name = "Driver type",
        values = c(none = 18, pollution = 16),
        breaks = c("none", "pollution"),
        labels = driver_kind_labels,
        guide = guide_legend(order = 1)
    ) +
    scale_y_continuous(labels = format_mape_axis) +
    coord_cartesian(clip = "off") +
    figure_theme +
    labs(
        x = expression(Delta * "AIC"),
        y = "MAPE"
    )


ggsave(
    filename = "graphs/fig3_prot2_monthly.pdf",
    width = 11,
    height = 8.5,
    units = "in",
)


prot_1_monthly %>%
    # Keep the best model for each driver kind, so the no-driver model does
    # not suppress the best model with a driver when it has a lower MAPE.
    group_by(dataset_name, driver_kind) %>%
    slice_min(mape, n = 1, with_ties = FALSE) %>%
    group_by(dataset_name) %>%
    select(dataset_name, lag, driver_kind, driver, aic, mape, ae) %>%
    mutate(delta_aic = aic - min(aic, na.rm = TRUE)) %>%
    bind_rows(
        prot_1_monthly_baseline %>%
            select(dataset_name, lag, driver_kind, driver, aic, mape, ae) %>%
            mutate(delta_aic = NA_real_)
    ) %>%
    arrange(dataset_name, lag, driver_kind) %>%
    write.csv("graphs/fig3_prot2_monthly.csv", row.names = FALSE)
