"use strict";

const EJEMPLOS = [
  "Gana dinero desde casa sin esfuerzo",
  "Haz clic aquí para reclamar tu premio gratis",
  "Recordatorio de tu cita médica de mañana",
  "Por favor firma el contrato adjunto, es urgente",
  "Feliz cumpleaños de parte de todo el equipo",
];

const $ = (id) => document.getElementById(id);
const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => (100 * x).toFixed(1).replace(".", ",") + " %";
const num = (x) => Number(x).toFixed(3).replace(".", ",");

const tabla = (cabecera, filas) => `<div class="tabla"><table><tr>${cabecera.map((c, i) =>
  `<th${i === 0 ? ' class="izq"' : ""}>${esc(c)}</th>`).join("")}</tr>${filas.map((f) =>
  `<tr>${f.map((c, i) => `<td${i === 0 ? ' class="izq"' : ""}>${esc(c)}</td>`).join("")}</tr>`).join("")}</table></div>`;

// Matriz de confusión con color: más oscuro = más correos (como la imagen PNG).
function mapaCalor(clases, matriz) {
  const mayor = Math.max(...matriz.flat(), 1);
  const filas = matriz.map((fila, i) => `<tr><th>${esc(clases[i])}</th>` + fila.map((n) => {
    const k = n / mayor;
    return `<td style="background:rgba(123,79,201,${(0.06 + 0.94 * k).toFixed(2)});color:${k > 0.45 ? "#fff" : "#1d2433"};font-weight:600">${n}</td>`;
  }).join("") + "</tr>").join("");
  return `<div class="tabla"><table><tr><th></th>${clases.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>${filas}</table></div>`;
}

function pintarEstado(e) {
  const d = e.datos, nombres = Object.keys(e.modelos);
  $("metricas").innerHTML =
    `<p class="nota">${d.train} correos de entrenamiento y ${d.test} de prueba. Se quitaron ${d.duplicados_train} duplicados y ${d.contradictorios} textos con etiquetas contradictorias.</p>` +
    "<h2>Comparación de algoritmos</h2>" +
    tabla(["Algoritmo", "Validación cruzada", "Prueba"], nombres.map((n) => [
      n + (n === e.principal ? " (principal)" : ""),
      `${pct(e.modelos[n].validacion_media)} ± ${pct(e.modelos[n].validacion_desv)}`,
      pct(e.modelos[n].exactitud_prueba)])) +
    '<p class="nota">El modelo principal se elige con la validación cruzada sobre el entrenamiento; la prueba solo evalúa.</p>' +
    nombres.map((n) => `<h2>${esc(n)} · prueba</h2>` + tabla(["Clase", "Precisión", "Recall", "F1", "Casos"],
      e.modelos[n].clases.map((c) => {
        const r = e.modelos[n].reporte[c];
        return [c, num(r.precision), num(r.recall), num(r["f1-score"]), r.support];
      }))).join("") +
    "<h2>Importancia de los ham de prueba</h2>" +
    tabla(["Nivel", "Correos"], Object.entries(e.importancia_ham_prueba)) +
    '<p class="nota">La importancia se calcula con reglas propias; el dataset no trae esa etiqueta, por eso no tiene exactitud.</p>';
  $("matrices").innerHTML = '<p class="nota">Filas: etiqueta real. Columnas: predicción.</p>' +
    nombres.map((n) => `<h2>${esc(n)}</h2>` + mapaCalor(e.modelos[n].clases, e.modelos[n].matriz)).join("");
}

function pintarResultado(r) {
  const final = r.resultado === "spam" ? "Spam" : `Ham — ${r.importancia}`;
  const lista = (l) => (l.length ? l.map(esc).join(", ") : "—");
  $("resultado").innerHTML =
    `<div class="veredicto ${r.resultado}">${esc(final)}</div>` +
    "<h2>Qué dice cada algoritmo</h2>" +
    tabla(["Algoritmo", "Predicción", "Probabilidad de spam"], r.modelos.map((m) => [m.nombre, m.prediccion, pct(m.prob_spam)])) +
    "<h2>Rasgos extraídos del texto</h2>" +
    tabla(["Rasgo", "Valor"], r.rasgos.map((x) => [x.descripcion, String(x.valor).replace(".", ",")])) +
    `<h2>Palabras que más pesan</h2><p class="palabras"><b>Hacia spam:</b> ${lista(r.palabras.spam)}</p><p class="palabras"><b>Hacia ham:</b> ${lista(r.palabras.ham)}</p>` +
    (r.importancia ? `<p class="palabras"><b>Importancia decidida por:</b> ${lista(r.coincidencias_importancia)}</p>` : "");
  $("resultado").hidden = false;
}

async function pedir(url, opciones) {
  const respuesta = await fetch(url, opciones);
  const datos = await respuesta.json();
  if (!respuesta.ok) throw new Error(datos.error || "Error del servidor.");
  return datos;
}

for (const ejemplo of EJEMPLOS) {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = ejemplo;
  b.addEventListener("click", () => { $("texto").value = ejemplo; $("texto").focus(); });
  document.querySelector(".ejemplos").append(b);
}

$("formulario").addEventListener("submit", async (evento) => {
  evento.preventDefault();
  const boton = $("enviar");
  $("error").textContent = ""; $("resultado").hidden = true;
  boton.disabled = true;
  try {
    pintarResultado(await pedir("/api/clasificar", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texto: $("texto").value }),
    }));
  } catch (error) {
    $("error").textContent = error.message === "Failed to fetch" ? "No se pudo conectar con el servidor." : error.message;
  } finally { boton.disabled = false; }
});

$("texto").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("formulario").requestSubmit(); });

for (const boton of document.querySelectorAll("nav button")) {
  boton.addEventListener("click", () => {
    for (const b of document.querySelectorAll("nav button")) {
      b.classList.toggle("activa", b === boton);
      $(b.dataset.vista).hidden = b !== boton;
    }
  });
}

if (location.protocol === "file:") {
  $("aviso").hidden = false;
  $("aviso").textContent = "Esta página necesita el servidor. Ejecuta «python servidor_web.py --abrir» y usa la dirección http://127.0.0.1:8000.";
} else {
  pedir("/api/estado").then(pintarEstado).catch(() => {
    $("aviso").hidden = false; $("aviso").textContent = "No se pudieron cargar las métricas del servidor.";
  });
}
