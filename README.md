# Waste-Bag Segmentation

Detect, segment and classify waste bags in street photos into three classes:
`food_waste`, `general_waste` and `recyclable_waste`.

> **Work in progress.** The code is being moved from a Colab notebook into a Python package.
> The full README with results, method and a live demo will follow.

## Repository layout

```
configs/        default settings (paths, seed, epochs, image sizes)
src/wastebags/  package: data loading, crops, training, two-stage pipeline, evaluation, figures
scripts/        command-line entry points
notebooks/      the Colab notebook (outputs stripped)
results/        result tables (CSV) and figures
docs/           method notes and presentation
app/            Gradio model explorer (runs locally, see docs/demo.md)
```

## License

Code is released under the [MIT License](LICENSE).
