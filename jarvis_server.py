import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


BASE_DIR = Path(__file__).resolve().parent
API_URL = "https://generativelanguage.googleapis.com/v1beta/models"
MAX_REQUEST_BYTES = 16_384
MAX_PROMPT_LENGTH = 2_000
SYSTEM_PROMPT = (
    "Você é J.A.R.V.I.S., um assistente prestativo que responde em português do Brasil. "
    "Esta interface só conversa por texto: você não controla dispositivos, não executa "
    "comandos no computador e não acessa dados do sistema. Nunca diga que realizou uma "
    "ação real; explique essa limitação quando necessário."
)


def extract_reply(result):
    if not isinstance(result, dict):
        return ""
    candidates = result.get("candidates", [])
    if not isinstance(candidates, list):
        return ""
    text_parts = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        content = candidate.get("content")
        if not isinstance(content, dict):
            continue
        parts = content.get("parts", [])
        if not isinstance(parts, list):
            continue
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
    return "\n".join(text_parts).strip()


class JarvisHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE_DIR), **kwargs)

    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send_response(302)
            self.send_header("Location", "/jarvis-pc.html")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if self.path == "/healthz":
            self.send_json(200, {"status": "ok"})
            return
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/chat":
            self.send_json(404, {"error": "Rota não encontrada."})
            return

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            self.send_json(
                503,
                {"error": "Configure GEMINI_API_KEY no ambiente do servidor para ativar o Gemini."},
            )
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Cabeçalho Content-Length inválido."})
            return
        if content_length <= 0 or content_length > MAX_REQUEST_BYTES:
            self.send_json(413, {"error": "A solicitação está vazia ou excede o limite permitido."})
            return

        try:
            request_data = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_json(400, {"error": "O corpo da solicitação precisa ser JSON válido."})
            return

        prompt = request_data.get("message") if isinstance(request_data, dict) else None
        if not isinstance(prompt, str) or not prompt.strip():
            self.send_json(400, {"error": "Digite uma mensagem antes de enviar."})
            return
        prompt = prompt.strip()
        if len(prompt) > MAX_PROMPT_LENGTH:
            self.send_json(413, {"error": f"A mensagem deve ter no máximo {MAX_PROMPT_LENGTH} caracteres."})
            return

        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        api_payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": 500},
        }
        api_request = Request(
            f"{API_URL}/{quote(model, safe='-')}:generateContent",
            data=json.dumps(api_payload).encode("utf-8"),
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(api_request, timeout=45) as response:
                result = json.loads(response.read())
        except HTTPError as error:
            if error.code == 401:
                message = (
                    "O Gemini rejeitou a chave (401). Confira se GEMINI_API_KEY contém a chave "
                    "completa criada no Google AI Studio, sem espaços ou aspas."
                )
            elif error.code == 403:
                message = "A chave do Gemini não tem permissão para usar este modelo ou endpoint (403)."
            elif error.code == 429:
                message = "Limite de uso ou faturamento da API Gemini atingido (429). Confira a cota e o faturamento do Google AI Studio."
            else:
                message = f"A API Gemini retornou HTTP {error.code}."
            self.send_json(502, {"error": message})
            return
        except (URLError, TimeoutError) as error:
            self.send_json(502, {"error": f"Não foi possível conectar à API Gemini: {error.reason if isinstance(error, URLError) else 'tempo esgotado'}."})
            return
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_json(502, {"error": "A API Gemini retornou uma resposta inválida."})
            return

        reply = extract_reply(result)
        if not reply:
            self.send_json(502, {"error": "A API Gemini não retornou uma resposta de texto."})
            return
        self.send_json(200, {"reply": reply})


if __name__ == "__main__":
    host = os.environ.get("JARVIS_HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", os.environ.get("JARVIS_PORT", "8001")))
    server = ThreadingHTTPServer((host, port), JarvisHandler)
    print(f"J.A.R.V.I.S. disponível em http://{host}:{port}/jarvis-pc.html")
    server.serve_forever()
