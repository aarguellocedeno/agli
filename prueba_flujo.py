import random
import re
import tempfile
from pathlib import Path

from app import create_app

tmp = Path(tempfile.mkdtemp()) / "prueba.db"
app = create_app({"DEMO": True, "TESTING": True, "ADMIN_TOKEN": "t0ken",
                  "SQLALCHEMY_DATABASE_URI": "sqlite:///" + tmp.as_posix()})
c = app.test_client()
rng = random.Random(3)


def csrf(html):
    return re.search(r'name="csrf" value="([^"]+)"', html).group(1)


def ok(r, donde):
    assert r.status_code == 200, f"{donde}: {r.status_code}"
    return r.get_data(as_text=True)


# acceso sin sesión -> redirige
assert c.get("/practicar").status_code == 302
# CSRF ausente -> 400
assert c.post("/entrar", data={"accion": "nuevo", "acepto": "si"}).status_code == 400

html = ok(c.get("/entrar"), "entrar")
assert 'name="acepto"' in html and "Antes de empezar" in html
# sin aceptar el consentimiento no se crea participante
r = c.post("/entrar", data={"accion": "nuevo", "csrf": csrf(html)})
assert "marca la casilla" in ok(r, "sin consentimiento")
# código inexistente o inválido
r = c.post("/entrar", data={"accion": "continuar", "codigo": "<script>", "csrf": csrf(html)})
assert "No encontramos ese código" in ok(r, "código inválido")
r = c.post("/entrar", data={"accion": "continuar", "codigo": "P99", "csrf": csrf(html)})
assert "No encontramos ese código" in ok(r, "código inexistente")
# aceptar: se asigna P01 y se muestra
r = c.post("/entrar", data={"accion": "nuevo", "acepto": "si", "csrf": csrf(html)})
assert r.status_code == 302 and r.headers["Location"].endswith("/bienvenida")
assert "P01" in ok(c.get("/bienvenida"), "bienvenida")

eventos, jefes, sesiones = set(), 0, 1
for n in range(1, 26):
    r = c.get("/practicar")
    if r.status_code == 302:                                
        res = ok(c.get("/resumen"), "resumen")
        assert "Terminaste la sesión" in res
        c.post("/nueva-sesion", data={"csrf": csrf(res)})
        sesiones += 1
        r = c.get("/practicar")
    html = ok(r, "practicar")
    letras = re.findall(r'name="opcion" value="([A-D])"', html)
    assert letras == ["A", "B", "C", "D"], letras
    jefes += "jefe-banda" in html
    r = c.post("/responder", data={"opcion": rng.choice(letras), "tiempo_ms": rng.randint(2000, 40000),
                                   "csrf": csrf(html)})
    assert r.status_code == 302 and r.headers["Location"].endswith("/resultado")
    res = ok(c.get("/resultado"), "resultado")
    assert "veredicto" in res
    for e in re.findall(r'class="(ev-\w+)"', res):
        eventos.add(e)
    # recargar /practicar sin responder no debe cambiar la pregunta
html1 = ok(c.get("/practicar"), "p1")
html2 = ok(c.get("/practicar"), "p2")
assert re.search(r'<p>(.{30})', html1.split('class="enunciado"')[1]).group(1) == \
       re.search(r'<p>(.{30})', html2.split('class="enunciado"')[1]).group(1), "la pregunta cambió al recargar"

prog = ok(c.get("/progreso"), "progreso")
assert "Tus colonias" in prog and "Insignias" in prog
# POST sin opción válida no rompe
r = c.post("/responder", data={"opcion": "Z", "csrf": csrf(html1)})
assert r.status_code == 302

# exportación protegida
assert c.get("/admin/exportar").status_code == 404
assert c.get("/admin/exportar?token=mal").status_code == 404
exp = ok(c.get("/admin/exportar?token=t0ken"), "exportar")
filas = exp.strip().splitlines()
print("filas exportadas:", len(filas) - 1, "| columnas:", len(filas[0].split(",")))
assert len(filas) - 1 == 25

assert c.get("/salir").status_code == 302
print("sesiones:", sesiones, "| preguntas de jefe vistas:", jefes, "| tipos de evento:", sorted(eventos))

# retomar con el código (minúsculas también) y numeración del siguiente participante
c.get("/salir")
html = ok(c.get("/entrar"), "entrar de nuevo")
r = c.post("/entrar", data={"accion": "continuar", "codigo": "p01", "csrf": csrf(html)})
assert r.status_code == 302 and r.headers["Location"].endswith("/practicar")
c2 = app.test_client()
h2 = ok(c2.get("/entrar"), "entrar 2")
c2.post("/entrar", data={"accion": "nuevo", "acepto": "si", "csrf": csrf(h2)})
assert "P02" in ok(c2.get("/bienvenida"), "bienvenida 2")
exp = c.get("/admin/exportar?token=t0ken").get_data(as_text=True)
assert exp.splitlines()[0].lstrip("\ufeff").startswith("codigo,es_prueba,consentimiento_utc")
assert "\nP01,0,20" in exp

# retroalimentación «¿Por qué?» y registro de apertura
c3 = app.test_client()
h3 = ok(c3.get("/entrar"), "entrar 3")
c3.post("/entrar", data={"accion": "nuevo", "acepto": "si", "csrf": csrf(h3)})
h3 = ok(c3.get("/practicar"), "practicar 3")
tok3 = csrf(h3)
c3.post("/responder", data={"csrf": tok3, "opcion": "A", "tiempo_ms": 2000})
h3 = ok(c3.get("/resultado"), "resultado 3")
assert 'class="porque"' in h3 and "¿Por qué" in h3 and tok3 in h3   # el script lleva el token CSRF
assert c3.post("/porque-abierto", data={"csrf": tok3}).status_code == 204
assert c3.post("/porque-abierto", data={}).status_code == 400       # sin token: rechazado
exp = c3.get("/admin/exportar?token=t0ken").get_data(as_text=True).splitlines()
cab = exp[0].lstrip("\ufeff").split(","); assert "abrio_porque" in cab
assert exp[-1].split(",")[cab.index("abrio_porque")] == "1"

print("OK: flujo completo sin errores")
