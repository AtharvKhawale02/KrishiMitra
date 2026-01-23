# Leaf Disease Detection System

A Django web application that detects leaf diseases using machine learning, with support for mobile camera capture and REST API endpoints.

## Quick Start (Windows)

Use the provided PowerShell script for easy setup:

```powershell
# Set up the project
.\tasks.ps1 setup

# Run migrations
.\tasks.ps1 migrate

# Start the development server
.\tasks.ps1 run
```

## Manual Setup Instructions

### 1. Create and activate virtual environment

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Mac/Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run migrations
```bash
python manage.py makemigrations
python manage.py migrate
```

### 4. Create superuser (optional)
```bash
python manage.py createsuperuser
```

### 5. Run the development server
```bash
python manage.py runserver
```

The application will be available at `http://127.0.0.1:8000/`

## PowerShell Tasks (Windows)

The `tasks.ps1` script provides convenient commands:

- `.\tasks.ps1 setup` - Set up virtual environment and install dependencies
- `.\tasks.ps1 migrate` - Run database migrations
- `.\tasks.ps1 run` - Start development server
- `.\tasks.ps1 superuser` - Create Django superuser
- `.\tasks.ps1 check` - Run system checks
- `.\tasks.ps1 clean` - Clean up project files
- `.\tasks.ps1 help` - Show all available commands

## Adding the ML Model

To use actual machine learning predictions instead of the dummy predictor:

1. Place your trained model file as `detection/model.h5`
2. Ensure TensorFlow is installed (included in requirements.txt)
3. Restart the server

The application will automatically detect and use the model. If the model is not found or TensorFlow is not available, it will use a dummy predictor that returns "Healthy" with 99% confidence.

## API Endpoints

- `POST /api/predict/` - Upload image for prediction (returns JSON)
- `POST /api/upload/` - ESP32-compatible upload endpoint (same functionality)

### Example API Usage

```bash
curl -X POST -F "image=@leaf.jpg" http://127.0.0.1:8000/api/predict/
```

Response:
```json
{
    "label": "Healthy",
    "confidence": 99.0,
    "remedy": "Your plant appears to be healthy! Continue with regular care..."
}
```

## Project Structure

```
leafdisease/
├── detection/              # Main Django app
│   ├── models.py          # LeafImage model
│   ├── views.py           # Web views
│   ├── api_views.py       # REST API views
│   ├── ml_model.py        # ML prediction logic
│   ├── recommendations.py # Treatment recommendations
│   ├── forms.py           # Django forms
│   ├── checks.py          # System health checks
│   └── model.h5           # ML model (place your model here)
├── templates/             # HTML templates
├── static/               # Static files (CSS, JS, images)
├── media/                # Uploaded images (created automatically)
├── manage.py             # Django management script
├── tasks.ps1             # PowerShell convenience script
└── requirements.txt      # Python dependencies
```

## Features

- Mobile camera capture support
- Image upload and prediction
- Treatment recommendations
- REST API for external integrations
- Fallback dummy predictor for development
- Clean, responsive UI with Tailwind CSS
- System health checks for ML dependencies
- PowerShell automation scripts

## Troubleshooting

### Common Issues

1. **TensorFlow Import Error**: This is expected if TensorFlow isn't installed. The app will use the dummy predictor.

2. **Model Not Found**: Place your `model.h5` file in the `detection/` directory.

3. **Permission Errors**: Make sure you have write permissions in the project directory for media uploads.

4. **Port Already in Use**: Change the port with `python manage.py runserver 8001`

### System Checks

Run `python manage.py check` to see if TensorFlow and the model are properly configured.

## License

This project is for educational purposes. Please ensure you have proper licenses for any production use.
