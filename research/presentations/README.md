# Mad in Herds presentations

The November 2026 posters and slides summarize the discovery and 40-task replication studies. The two finished decks and their editable 1920 × 1080 HTML slides are in [six-slide](six-slide/slides.pdf) and [eight-slide](eight-slide/slides.pdf). The [poster](posters/poster.png) and its HTML variants are in [posters](posters/). Open individual HTML files in a browser. The early standalone poster loads Google Fonts when available.

The eight-slide deck draws five result charts from the frozen [task-level errors](../manuscript/task_metrics.json) and [Study 2 summaries](../manuscript/s2_results.json). The [figure provenance](eight-slide/figure-provenance.json) records the input hash, resampling seed, intervals and plotted means. The slide explanations reflect the November presentation. For later changes to the interpretation of contrasts, see the manuscript on the `revision/arxiv-v1` branch.

After installing the repository's paper dependencies, run this command from the repository root to redraw the SVG charts, their PNG counterparts and the provenance JSON.

```sh
.venv/bin/python research/presentations/eight-slide/plot_results.py
```

Relative paths resolve from the script. The deck HTML uses the SVGs in [assets](assets/). The [logo source record](assets/official-logo-sources.json) identifies the original model logos.
