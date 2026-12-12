/* ------------------------------------------------------------------
   Surface Defects — page behaviour
   Everything here is enhancement only: the page reads fine without it.
   ------------------------------------------------------------------ */

(function () {
  "use strict";

  /* 1. The tile mosaic from the cover ---------------------------------
     0 = bare tile, 1 = light copper, 2 = copper, 3 = gold.
     Decoration only: it is the same motif as the title slide. */
  var MOSAIC = [
    "0000000",
    "0001200",
    "0012300",
    "0023100",
    "0011100",
    "0000000",
    "0000000"
  ];

  var mosaic = document.getElementById("mosaic");
  if (mosaic) {
    var html = "";
    for (var r = 0; r < MOSAIC.length; r++) {
      for (var c = 0; c < MOSAIC[r].length; c++) {
        var kind = MOSAIC[r].charAt(c);
        var cls = kind === "0" ? "" : ' class="t' + kind + '"';
        html += "<i" + cls + ' style="--i:' + (r * MOSAIC[r].length + c) + '"></i>';
      }
    }
    mosaic.innerHTML = html;
  }

  /* 2. Reading progress ----------------------------------------------- */
  var bar = document.getElementById("progress-bar");
  var ticking = false;

  function paintProgress() {
    if (!bar) return;
    var doc = document.documentElement;
    var max = doc.scrollHeight - window.innerHeight;
    var ratio = max > 0 ? window.scrollY / max : 0;
    bar.style.width = Math.min(100, Math.max(0, ratio * 100)) + "%";
    ticking = false;
  }

  function onScroll() {
    if (ticking) return;
    ticking = true;
    window.requestAnimationFrame(paintProgress);
  }

  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll);
  paintProgress();

  /* 3. Fade and slide in or out as blocks cross the viewport edges. */
  var items = Array.prototype.slice.call(document.querySelectorAll(".reveal"));
  if ("IntersectionObserver" in window) {
    var show = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        entry.target.classList.toggle("in", entry.isIntersecting && entry.intersectionRatio >= .12);
      });
    }, { rootMargin: "-63px 0px 0px 0px", threshold: .12 });
    items.forEach(function (el) { show.observe(el); });
    document.documentElement.classList.add("scroll-motion");
  }

  /* 4. Highlight the section being read ------------------------------- */
  var navLinks = Array.prototype.slice.call(document.querySelectorAll(".nav a"));
  var sections = navLinks
    .map(function (link) { return document.querySelector(link.getAttribute("href")); })
    .filter(Boolean);

  if ("IntersectionObserver" in window && sections.length) {
    var current = null;
    var track = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        if (current === entry.target.id) return;
        current = entry.target.id;
        navLinks.forEach(function (link) {
          var on = link.getAttribute("href") === "#" + current;
          link.classList.toggle("active", on);
          if (on) {
            link.setAttribute("aria-current", "true");
          } else {
            link.removeAttribute("aria-current");
          }
        });
      });
    }, { rootMargin: "-45% 0px -50% 0px", threshold: 0 });

    sections.forEach(function (section) { track.observe(section); });
  }

  /* 5. Count the result numbers up as they arrive --------------------- */
  var counters = Array.prototype.slice.call(document.querySelectorAll("[data-count]"));
  var still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function countUp(el) {
    var target = parseFloat(el.getAttribute("data-count"));
    var decimals = parseInt(el.getAttribute("data-decimals") || "0", 10);
    var suffix = el.getAttribute("data-suffix") || "";
    var duration = 1100;
    var started = null;

    function step(now) {
      if (started === null) started = now;
      var t = Math.min(1, (now - started) / duration);
      var eased = 1 - Math.pow(1 - t, 3);
      el.textContent = (target * eased).toFixed(decimals) + suffix;
      if (t < 1) {
        window.requestAnimationFrame(step);
      } else {
        el.textContent = target.toFixed(decimals) + suffix;
      }
    }
    window.requestAnimationFrame(step);
  }

  if (counters.length && !still && "IntersectionObserver" in window) {
    var watchCounts = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        watchCounts.unobserve(entry.target);
        countUp(entry.target);
      });
    }, { threshold: 0.7 });

    counters.forEach(function (el) { watchCounts.observe(el); });
  }

  /* 6. Full-size confusion matrix ------------------------------------- */
  var lightbox = document.getElementById("lightbox");
  var openBtn = document.getElementById("matrix-open");
  var closeBtn = document.getElementById("lightbox-close");

  function openLightbox() {
    if (!lightbox) return;
    lightbox.hidden = false;
    document.body.style.overflow = "hidden";
    if (closeBtn) closeBtn.focus();
  }

  function closeLightbox() {
    if (!lightbox || lightbox.hidden) return;
    lightbox.hidden = true;
    document.body.style.overflow = "";
    if (openBtn) openBtn.focus();
  }

  if (openBtn) openBtn.addEventListener("click", openLightbox);
  if (closeBtn) closeBtn.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", function (event) {
      if (event.target === lightbox) closeLightbox();
    });
  }
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") closeLightbox();
  });
})();
