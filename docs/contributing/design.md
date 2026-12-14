```{include} ../design/README.md
```

## The colors

| Name | Token | Day | Night | Used for |
| --- | --- | --- | --- | --- |
| Porcelain | `--vl-paper` | <span class="vl-swatch" style="background:#F7F5F1"></span> `#F7F5F1` | <span class="vl-swatch" style="background:#120B0E"></span> `#120B0E` | The page |
| Panel | `--vl-panel` | <span class="vl-swatch" style="background:#EFEBE4"></span> `#EFEBE4` | <span class="vl-swatch" style="background:#1C1216"></span> `#1C1216` | Code, footer, quiet fields |
| Ink | `--vl-ink` | <span class="vl-swatch" style="background:#16131A"></span> `#16131A` | <span class="vl-swatch" style="background:#EFE9E1"></span> `#EFE9E1` | Text; the market in charts |
| Muted | `--vl-muted` | <span class="vl-swatch" style="background:#4E4B52"></span> `#4E4B52` | <span class="vl-swatch" style="background:#ADA5AB"></span> `#ADA5AB` | Secondary text, axis labels |
| Rule | `--vl-rule` | <span class="vl-swatch" style="background:#D3CBBD"></span> `#D3CBBD` | <span class="vl-swatch" style="background:#3F2F35"></span> `#3F2F35` | Hairlines and gridlines |
| Oxblood | `--vl-oxblood` | <span class="vl-swatch" style="background:#4A0F1D"></span> `#4A0F1D` | <span class="vl-swatch" style="background:#2B0A13"></span> `#2B0A13` | One field per view; the model in charts |
| Brass | `--vl-brass` | <span class="vl-swatch" style="background:#B89155"></span> `#B89155` | <span class="vl-swatch" style="background:#CDA66A"></span> `#CDA66A` | The one thing that matters |
| Gilt | `--vl-gilt` | <span class="vl-swatch" style="background:#E2C48F"></span> `#E2C48F` | <span class="vl-swatch" style="background:#E2C48F"></span> `#E2C48F` | Brass on oxblood |
| Brass deep | `--vl-brass-deep` | <span class="vl-swatch" style="background:#7A5C2C"></span> `#7A5C2C` | <span class="vl-swatch" style="background:#CDA66A"></span> `#CDA66A` | Brass lines and text on porcelain |
| Prussian | `--vl-prussian` | <span class="vl-swatch" style="background:#1E3A5F"></span> `#1E3A5F` | <span class="vl-swatch" style="background:#8EAFD4"></span> `#8EAFD4` | A second series in charts |
| Signal | `--vl-signal` | <span class="vl-swatch" style="background:#B8301A"></span> `#B8301A` | <span class="vl-swatch" style="background:#F06A4A"></span> `#F06A4A` | A failure, with a shape and a label |

## The tokens

These are the values every part of Vollum copies. A test fails if the Matplotlib style
or this site's theme drifts from them.

```{literalinclude} ../design/tokens.css
:language: css
```
