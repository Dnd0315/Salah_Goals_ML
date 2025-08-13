# Utiliser l’image Python
FROM python:3.9

# Définir le dossier de travail
WORKDIR /app

# Copier les fichiers nécessaires
COPY app.py salah_model.pkl requirements.txt ./

# Installer les dépendances
RUN pip install -r requirements.txt

# Exposer le port de l’API
EXPOSE 8000

# Commande pour lancer l’API
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]