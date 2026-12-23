FROM python:3.14-slim
WORKDIR /srv
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY app ./app
# Le modèle n'est pas copié : il est monté au lancement (-v .../models:/srv/models).
# Dans le conteneur, localhost n'est pas le PC : on vise l'Ollama de l'hôte.
ENV OLLAMA_URL=http://host.docker.internal:11434/api/chat
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
