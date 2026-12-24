# Diagrams

Editable sources end in `.drawio`; each `.svg` is an export on an opaque white background. `overview-en` is shown in the README. `overview` and, for phones, `overview-narrow` are in Vietnamese and are copied to the page.

```bash
for name in overview overview-narrow overview-en; do
  drawio -x -f svg --theme light -o docs/diagrams/$name.svg docs/diagrams/$name.drawio
done
cp docs/diagrams/overview.svg web/diagram.svg
cp docs/diagrams/overview-narrow.svg web/diagram-narrow.svg
```

Icons: Tabler Icons 3.38 (MIT).
