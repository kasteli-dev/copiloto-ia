# ============================================================
# PASO 1 · Primera llamada a un LLM (con resiliencia)
# Conceptos: LLM sin estado, tokens, temperature, coste,
#            timeouts, reintentos y modelo de respaldo
# ============================================================
import time
from google import genai
from google.genai import types

# Timeout de 30 s: si Google no responde, fallamos rápido en vez de quedarnos colgados.
client = genai.Client(http_options=types.HttpOptions(timeout=30_000))

# Orden de preferencia: los más nuevos primero; fuera los retirados (2.5) y los de imagen.
modelos = sorted(
    [m.name for m in client.models.list()
     if "flash" in m.name and "generateContent" in (m.supported_actions or [])
     and "image" not in m.name and "2.5" not in m.name],
    reverse=True)
print("Modelos disponibles:", modelos)

def preguntar(pregunta, temperatura):
    """Prueba cada modelo; si da error temporal (503/429), pasa al siguiente."""
    for modelo in modelos:
        try:
            r = client.models.generate_content(
                model=modelo,
                contents=pregunta,
                config=types.GenerateContentConfig(temperature=temperatura),
            )
            return modelo, r
        except Exception as e:
            print(f"  ⚠️ {modelo} falla ({str(e)[:30]}...). Pruebo otro.")
            time.sleep(2)
    raise RuntimeError("Todos los modelos saturados. Prueba en unos minutos.")

# Un LLM NO tiene memoria: cada llamada empieza de cero.
pregunta = "En una frase: ¿qué es el AI Act europeo?"

# TEMPERATURE: 0 = elige siempre lo más probable (estable); 1.5 = se arriesga (variado).
for temp in [0, 1.5]:
    for intento in range(3):
        modelo, r = preguntar(pregunta, temp)
        u = r.usage_metadata  # la "factura" en tokens de esta llamada
        print(f"\n[{modelo} · temp={temp} #{intento+1}] {r.text}")
        # Si total > entrada + salida, la diferencia son tokens de "pensamiento" (también se pagan).
        print(f"  tokens -> entrada: {u.prompt_token_count}, "
              f"salida: {u.candidates_token_count}, total: {u.total_token_count}")