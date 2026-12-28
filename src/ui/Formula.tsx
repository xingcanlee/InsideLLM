import temml from "temml"

// Temml groups a parenthesized base into one mrow, so a nested superscript
// raises the outer transpose again. Attach T to the closing delimiter.
// In the Delta rule give the accented base and the closing parenthesis
// the same height for script placement, independent of the math font.
function typesetTranspose(tex: string) {
  if (!tex.includes("^\\top")) return tex
  const base = tex.replace(/(\\(?:hat|bar)\s*(?:\{\w\}|\w))(?=_\w\^\\top\b)/g, "\\smash[t]{$1}")
  return base
    .replace(/\)(?=\^\\top\b)/g, base === tex ? "\\rparen" : "\\smash[t]{\\rparen}")
    .replace(/\](?=\^\\top\b)/g, "\\rbrack")
    .replace(/\^\\top\b/g, "^{\\mathrm{T}}")
}

// MathML's math-auto can substitute missing mathematical italic Greek glyphs
// on Linux. Keep Greek identifiers in the basic Unicode block and style them.
function render(tex: string, displayMode?: boolean) {
  return temml
    .renderToString(typesetTranspose(tex), { displayMode, trust: false, throwOnError: true })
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
