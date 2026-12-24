| File | What it shows |
|---|---|
| `make_reading.py` | Writes the draw.io source; edit the layout here |
| `reading.drawio`, `reading.svg` | How one image is read in the page |

The export has an opaque white background, so it reads in dark mode too. Rebuild it after a change:

```bash
python docs/diagrams/make_reading.py
drawio -x -f svg --theme light -b 10 -o docs/diagrams/reading.svg docs/diagrams/reading.drawio
```

Icons in `icons/` come from [Tabler Icons](https://tabler.io/icons) 3.31.0 (MIT).
