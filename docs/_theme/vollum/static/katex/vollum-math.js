/* Draw the page's formulas with KaTeX, served from this site.
 * Sphinx writes inline math as \( \) in span.math and display math as \[ \] in
 * div.math. Pages without math never load this file. */
(function () {
  "use strict";
  var here = document.currentScript.src.replace(/[^/]*$/, "");

  var css = document.createElement("link");
  css.rel = "stylesheet";
  css.href = here + "katex.min.css";
  document.head.appendChild(css);

  function strip(tex, open, close) {
    tex = tex.trim();
    if (tex.slice(0, open.length) === open && tex.slice(-close.length) === close) {
      return tex.slice(open.length, tex.length - close.length);
    }
    return tex;
  }

  function draw() {
    var options = { throwOnError: false, output: "htmlAndMathml", strict: "ignore",
                    macros: { "\\E": "\\mathbb{E}" } };
    document.querySelectorAll("span.math").forEach(function (el) {
      var tex = strip(el.textContent, "\\(", "\\)");
      window.katex.render(tex, el, Object.assign({ displayMode: false }, options));
    });
    document.querySelectorAll("div.math").forEach(function (el) {
      var label = el.querySelector("span.eqno");
      if (label) label.remove();
      var tex = strip(el.textContent, "\\[", "\\]");
      window.katex.render(tex, el, Object.assign({ displayMode: true }, options));
      if (label) el.insertBefore(label, el.firstChild);
    });
  }

  var script = document.createElement("script");
  script.src = here + "katex.min.js";
  script.onload = function () {
    if (document.readyState !== "loading") draw();
    else document.addEventListener("DOMContentLoaded", draw);
  };
  document.head.appendChild(script);
})();
