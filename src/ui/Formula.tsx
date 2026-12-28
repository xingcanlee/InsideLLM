import temml from "temml"

// MathML's math-auto can substitute missing mathematical italic Greek glyphs
// on Linux. Keep Greek identifiers in the basic Unicode block and style them.
function render(tex: string, displayMode?: boolean) {
  return temml
    .renderToString(tex, { displayMode, trust: false, throwOnError: true })
    .replace(/<mi>(\p{Script=Greek})<\/mi>/gu, '<mi mathvariant="normal" class="greek-id">$1</mi>')
}
export function Formula(p: { tex: string; display?: boolean }) {
  return <span class="formula" innerHTML={render(p.tex, p.display)} />
}
export function Value(p: { text: string }) {
  const numeric = () =>
    p.text.startsWith("\\lfloor ") ||
    /^(?:[0-9]+(?:\.[0-9]+)?|[0-9HKNWBk()+ ]*\\(?:times|to|leq) .*)$/.test(p.text)
  return <>{numeric() ? <Formula tex={p.text} /> : p.text}</>
}
