import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import { App } from "./App";

// ReaViz rounds getTotalLength() on a hidden path; a path drawn before its
// container has a size has no length yet and returns undefined in Chrome.
if (typeof SVGPathElement !== "undefined") {
  const getTotalLength = SVGPathElement.prototype.getTotalLength;
  SVGPathElement.prototype.getTotalLength = function () {
    const length = getTotalLength.call(this);
    return Number.isFinite(length) ? length : 0;
  };
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
