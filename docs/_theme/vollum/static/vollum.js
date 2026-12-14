/* Vollum docs: day and night switch, copy buttons, the contents menu on small
 * screens, and the "On this page" marker. Every page works without it. */
(function () {
  "use strict";
  var root = document.documentElement;

  function isDark() {
    if (root.dataset.theme) return root.dataset.theme === "dark";
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  }

  function labelThemeButton(button) {
    button.setAttribute("aria-label", isDark() ? "Switch to the day page" : "Switch to the night page");
  }

  function setUpThemeButton() {
    var button = document.querySelector(".vl-theme");
    if (!button) return;
    labelThemeButton(button);
    button.addEventListener("click", function () {
      var next = isDark() ? "light" : "dark";
      root.dataset.theme = next;
      try { localStorage.setItem("vollum-theme", next); } catch (e) {}
      labelThemeButton(button);
    });
  }

  function languageOf(block) {
    var match = block.className.match(/highlight-([\w+-]+)/);
    if (!match) return "";
    var name = match[1];
    var names = { ipython3: "Python", python: "Python", pycon: "Python session", sh: "Shell",
                  bash: "Shell", console: "Shell", toml: "TOML", yaml: "YAML", text: "Output",
                  css: "CSS", default: "Python", none: "" };
    return Object.prototype.hasOwnProperty.call(names, name) ? names[name] : name;
  }

  function textToCopy(pre) {
    var clone = pre.cloneNode(true);
    // Leave out prompts and printed output in Python sessions.
    clone.querySelectorAll(".gp, .go").forEach(function (el) { el.remove(); });
    return clone.textContent.replace(/\n+$/, "\n");
  }

  function setUpCodeBlocks() {
    var blocks = document.querySelectorAll('.vl-body div[class^="highlight-"], .vl-body div[class*=" highlight-"]');
    blocks.forEach(function (block) {
      if (block.closest(".cell_output")) return;
      var pre = block.querySelector("pre");
      if (!pre) return;
      var head = document.createElement("div");
      head.className = "vl-code-head";
      var label = document.createElement("span");
      label.textContent = languageOf(block);
      var button = document.createElement("button");
      button.type = "button";
      button.className = "vl-copy";
      button.textContent = "Copy";
      button.setAttribute("aria-label", "Copy this code");
      button.addEventListener("click", function () {
        var done = function (text) {
          button.textContent = text;
          setTimeout(function () { button.textContent = "Copy"; }, 1600);
        };
        if (!navigator.clipboard) { done("Select and copy"); return; }
        navigator.clipboard.writeText(textToCopy(pre)).then(
          function () { done("Copied"); },
          function () { done("Select and copy"); }
        );
      });
      head.appendChild(label);
      head.appendChild(button);
      block.insertBefore(head, block.firstChild);
    });
  }

  function setUpMenu() {
    var button = document.querySelector(".vl-menu");
    var sidebar = document.getElementById("vl-sidebar");
    if (!button || !sidebar) return;
    button.addEventListener("click", function () {
      var open = sidebar.classList.toggle("vl-open");
      button.setAttribute("aria-expanded", open ? "true" : "false");
      if (open) sidebar.querySelector("a") && sidebar.querySelector("a").focus();
    });
  }

  function setUpOnThisPage() {
    var links = Array.prototype.slice.call(document.querySelectorAll(".vl-onpage a[href^='#']"));
    if (!links.length || !("IntersectionObserver" in window)) return;
    var byId = {};
    links.forEach(function (a) { byId[decodeURIComponent(a.hash.slice(1))] = a; });
    var visible = {};
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) { visible[entry.target.id] = entry.isIntersecting; });
      var first = null;
      links.forEach(function (a) {
        var id = decodeURIComponent(a.hash.slice(1));
        if (!first && visible[id]) first = a;
      });
      if (first) {
        links.forEach(function (a) { a.classList.remove("vl-active"); });
        first.classList.add("vl-active");
      }
    }, { rootMargin: "0px 0px -65% 0px" });
    Object.keys(byId).forEach(function (id) {
      var section = document.getElementById(id);
      if (section) observer.observe(section);
    });
  }

  function ready(fn) {
    if (document.readyState !== "loading") fn();
    else document.addEventListener("DOMContentLoaded", fn);
  }

  ready(function () {
    setUpThemeButton();
    setUpCodeBlocks();
    setUpMenu();
    setUpOnThisPage();
  });
})();
