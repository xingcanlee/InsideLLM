import temml from "temml"

// All expressions are authored locally. Temml emits native MathML, in static builds.
export function Formula(p: { tex: string; display?: boolean }) {
  return (
    <span
      class="formula"
      innerHTML={temml.renderToString(p.tex, { displayMode: p.display, trust: false, throwOnError: true })}
    />
  )
}
export function Value(p: { text: string }) {
  const numeric = () =>
    p.text.startsWith("\\lfloor ") ||
    /^(?:[0-9]+(?:\.[0-9]+)?|[0-9HKNW()+ ]*\\(?:times|to|leq) .*)$/.test(p.text)
  return <>{numeric() ? <Formula tex={p.text} /> : p.text}</>
}
