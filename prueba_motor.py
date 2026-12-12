import random
import re
import tempfile
from pathlib import Path

from app import create_app

tmp = Path(tempfile.mkdtemp()) / "motor.db"
app = create_app({"DEMO": True, "TESTING": True, "ADMIN_TOKEN": "tok",
                  "SQLALCHEMY_DATABASE_URI": "sqlite:///" + tmp.as_posix()})
csrf = lambda h: re.search(r'name="csrf" value="([^"]+)"', h).group(1)
rng = random.Random(5)

inv = app.test_client()
assert inv.get("/admin/motor").status_code == 404            # sin activar, la ruta no existe
assert inv.get("/admin/motor?token=malo").status_code == 404
assert inv.get("/admin/motor?token=tok").status_code == 302  # activa el modo en este navegador
h = inv.get("/entrar").get_data(as_text=True)
inv.post("/entrar", data={"accion": "nuevo", "acepto": "si", "csrf": csrf(h)})
assert "T01" in inv.get("/bienvenida").get_data(as_text=True)   # en modo investigador: código de prueba
for _ in range(14):
    h = inv.get("/practicar", follow_redirects=True).get_data(as_text=True)
    if 'id="form-pregunta"' not in h:
        inv.post("/nueva-sesion", data={"csrf": csrf(h)})
        h = inv.get("/practicar").get_data(as_text=True)
    assert "¿por qué esta pregunta?" in h
    inv.post("/responder", data={"csrf": csrf(h), "opcion": rng.choice("ABCD"), "tiempo_ms": 3000})
    assert "qué cambió con esta respuesta" in inv.get("/resultado").get_data(as_text=True)
h = inv.get("/admin/motor").get_data(as_text=True)
uid = re.search(r"/admin/motor/(\d+)", h).group(1)
h = inv.get(f"/admin/motor/{uid}").get_data(as_text=True)
assert "Decisión por decisión" in h and h.count("Por qué:") == 14

# un participante normal no ve nada del motor
est = app.test_client()
h = est.get("/entrar").get_data(as_text=True)
est.post("/entrar", data={"accion": "nuevo", "acepto": "si", "csrf": csrf(h)})
assert "P01" in est.get("/bienvenida").get_data(as_text=True)
assert "Motor adaptativo" not in est.get("/practicar").get_data(as_text=True)
assert est.get(f"/admin/motor/{uid}").status_code == 404
print("OK: modo investigador sin errores")
