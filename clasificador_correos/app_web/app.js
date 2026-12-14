"use strict";

// Naive Bayes gaussiano con los parámetros entrenados en Python.
function predecir(m, x) {
  const z = x.map((v, i) => (v - m.media[i]) / m.escala[i]);
  const puntos = m.clases.map((_, c) => z.reduce(
    (suma, v, i) => suma - 0.5 * (Math.log(2 * Math.PI * m.var[c][i]) + (v - m.theta[c][i]) ** 2 / m.var[c][i]),
    Math.log(m.priori[c])));
  return m.clases[puntos.indexOf(Math.max(...puntos))];
}

function clasificar(x) {
  const ruta = predecir(MODELO.filtro, x);
  return ruta === "spam" ? "spam" : predecir(MODELO.importancia, x);
}

// Mismas reglas de validación que la consola. Devuelve null si no es válido.
function leer(texto, regla) {
  const t = texto.trim();
  const patron = regla.entero ? /^\d+$/ : /^(\d+([.,]\d*)?|[.,]\d+)$/;
  if (!patron.test(t)) return null;
  const n = Number(t.replace(",", "."));
  return n >= regla.minimo && n <= regla.maximo ? n : null;
}

const formulario = document.getElementById("formulario");
const resultado = document.getElementById("resultado");

for (const r of MODELO.rasgos) {
  const control = r.nombre === "dominio_sospechoso"
    ? `<select name="${r.nombre}"><option value="0">No</option><option value="1">Sí</option></select>`
    : `<input name="${r.nombre}" inputmode="${r.entero ? "numeric" : "decimal"}" placeholder="${r.minimo} a ${r.maximo}" autocomplete="off">`;
  const titulo = r.nombre === "dominio_sospechoso" ? "Dominio sospechoso" : r.descripcion;
  formulario.insertAdjacentHTML("beforeend", `<label>${titulo}${control}<small></small></label>`);
}
formulario.insertAdjacentHTML("beforeend", "<button>Clasificar</button>");

formulario.addEventListener("input", () => { resultado.textContent = ""; resultado.className = ""; });

formulario.addEventListener("submit", (evento) => {
  evento.preventDefault();
  const x = MODELO.rasgos.map((r) => {
    const campo = formulario.elements[r.nombre];
    const valor = leer(campo.value, r);
    campo.parentElement.querySelector("small").textContent = valor === null
      ? `Escribe un ${r.entero ? "entero" : "número"} entre ${r.minimo} y ${r.maximo}.` : "";
    return valor;
  });
  if (x.includes(null)) { resultado.textContent = ""; resultado.className = ""; return; }
  const final = clasificar(x);
  resultado.textContent = final === "spam" ? "Spam" : `Ham — ${final}`;
  resultado.className = final === "spam" ? "spam" : "ham";
});

const tabla = (filas) => `<div class="tabla"><table>${filas.map((f, i) =>
  `<tr>${f.map((c, j) => (i === 0 || j === 0 ? `<th>${c}</th>` : `<td>${c}</td>`)).join("")}</tr>`).join("")}</table></div>`;

document.getElementById("metricas").innerHTML = MODELO.etapas.map((e) =>
  `<h2>${e.titulo}</h2>` + tabla([
    ["Clase", "Precisión", "Recall", "F1", "Casos"],
    ...e.clases.map((c) => {
      const m = e.reporte[c];
      return [c, m.precision.toFixed(3), m.recall.toFixed(3), m["f1-score"].toFixed(3), m.support];
    }),
  ])).join("") + `<p>Exactitud de la cascada completa: <b>${(100 * MODELO.exactitud).toFixed(1)}%</b></p>`;

document.getElementById("matrices").innerHTML = "<p>Filas: etiqueta real. Columnas: predicción.</p>" +
  MODELO.etapas.map((e) => `<h2>${e.titulo}</h2>` + mapaCalor(e)).join("");

// Matriz de confusión con color: más oscuro = más correos (como la imagen PNG).
function mapaCalor(e) {
  const mayor = Math.max(...e.matriz.flat());
  const fila = (f, i) => `<tr><th>${e.clases[i]}</th>` + f.map((n) => {
    const k = n / mayor;
    const fondo = `rgba(36, 80, 143, ${(0.06 + 0.94 * k).toFixed(2)})`;
    return `<td style="background:${fondo};color:${k > 0.45 ? "#fff" : "#1d2433"};font-weight:600">${n}</td>`;
  }).join("") + "</tr>";
  return `<div class="tabla"><table><tr><th></th>${e.clases.map((c) => `<th>${c}</th>`).join("")}</tr>` +
    e.matriz.map(fila).join("") + "</table></div>";
}

for (const boton of document.querySelectorAll("nav button")) {
  boton.addEventListener("click", () => {
    for (const b of document.querySelectorAll("nav button")) {
      b.classList.toggle("activa", b === boton);
      document.getElementById(b.dataset.vista).hidden = b !== boton;
    }
  });
}
