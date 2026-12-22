import { render } from "@solidjs/web"
import { Study } from "./mhc"
import { Explorer } from "./explorer"
import "./mhc.css"
import "./theme.css"
import "./explorer.css"
import "./studio.css"

const previous = location.pathname.endsWith("/mhc.html") || location.hash === "#mhc"
render(() => (previous ? <Study /> : <Explorer />), document.getElementById("root")!)
