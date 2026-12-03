#!/usr/bin/env Rscript
# Generate P0 golden fixtures by calling PerformanceAnalytics only.
# Usage: Rscript tests/oracles/generate_p0_performanceanalytics.R

suppressPackageStartupMessages({
  library(PerformanceAnalytics)
  library(jsonlite)
})

input_path <- "tests/fixtures/oracles/p0_inputs.json"
output_path <- "tests/fixtures/oracles/p0_performanceanalytics.json"
scale <- 252

input <- fromJSON(input_path, simplifyVector = TRUE)
cases <- input$cases
results <- list()

safe <- function(expr) {
  tryCatch(as.numeric(expr), error = function(e) NA_real_, warning = function(w) NA_real_)
}

for (name in names(cases)) {
  case <- cases[[name]]
  dates <- as.Date(case$dates)
  ra <- xts::xts(case$returns, order.by = dates)
  rb <- xts::xts(case$benchmark, order.by = dates)
  results[[name]] <- list(
    tracking_error = safe(TrackingError(ra, rb, scale = scale)),
    active_premium_arithmetic = safe(ActivePremium(ra, rb, scale = scale)),
    m_squared_cagr_population = safe(MSquared(ra, rb, Rf = 0)),
    m_squared_excess_geometric = safe(MSquaredExcess(ra, rb, Rf = 0, Method = "geometric")),
    m_squared_excess_arithmetic = safe(MSquaredExcess(ra, rb, Rf = 0, Method = "arithmetic")),
    m_squared_sortino_cagr = safe(M2Sortino(ra, rb, MAR = 0)),
    m_squared_sortino_rf = safe(
      M2Sortino(ra, rb, MAR = (1.05)^(1 / scale) - 1)
    ),
    minimum_track_record_length_ignored_moments = safe(
      MinTrackRecord(
        R = ra,
        Rf = 0,
        refSR = 0,
        p = 0.95,
        ignore_skewness = TRUE,
        ignore_kurtosis = TRUE
      )$min_TRL
    ),
    minimum_track_record_length_full_moments = safe(
      MinTrackRecord(
        R = ra,
        Rf = 0,
        refSR = 0,
        p = 0.95,
        ignore_skewness = FALSE,
        ignore_kurtosis = FALSE
      )$min_TRL
    ),
    average_recovery = safe(AverageRecovery(ra)),
    average_length = safe(AverageLength(ra)),
    max_drawdown = safe(maxDrawdown(ra))
  )
}

payload <- list(
  metadata = list(
    generated_by = "tests/oracles/generate_p0_performanceanalytics.R",
    r_version = R.version.string,
    performanceanalytics_version = as.character(packageVersion("PerformanceAnalytics")),
    scale = scale,
    risk_free = 0,
    note = "Values are direct PerformanceAnalytics library outputs; no formulas are implemented here."
  ),
  cases = results
)
writeLines(toJSON(payload, auto_unbox = TRUE, na = "null", digits = NA, pretty = TRUE), output_path)
