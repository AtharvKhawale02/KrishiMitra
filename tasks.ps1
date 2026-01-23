# PowerShell script for common Django tasks
# Usage: .\tasks.ps1 <command>

param(
    [Parameter(Position=0)]
    [string]$Command = "help"
)

$PythonExe = ".\\.venv\\Scripts\\python.exe"

switch ($Command.ToLower()) {
    "setup" {
        Write-Host "Setting up the project..." -ForegroundColor Green
        python -m venv .venv
        & .\.venv\Scripts\activate
        pip install -r requirements.txt
        Write-Host "Setup complete! Run 'tasks.ps1 migrate' next." -ForegroundColor Green
    }
    
    "migrate" {
        Write-Host "Running database migrations..." -ForegroundColor Green
        & $PythonExe manage.py makemigrations
        & $PythonExe manage.py migrate
    }
    
    "run" {
        Write-Host "Starting development server..." -ForegroundColor Green
        & $PythonExe manage.py runserver
    }
    
    "superuser" {
        Write-Host "Creating superuser..." -ForegroundColor Green
        & $PythonExe manage.py createsuperuser
    }
    
    "shell" {
        Write-Host "Starting Django shell..." -ForegroundColor Green
        & $PythonExe manage.py shell
    }
    
    "test" {
        Write-Host "Running tests..." -ForegroundColor Green
        & $PythonExe manage.py test
    }
    
    "check" {
        Write-Host "Running system checks..." -ForegroundColor Green
        & $PythonExe manage.py check
    }
    
    "testsetup" {
        Write-Host "Testing setup..." -ForegroundColor Green
        & $PythonExe manage.py test_setup
    }
    
    "collectstatic" {
        Write-Host "Collecting static files..." -ForegroundColor Green
        & $PythonExe manage.py collectstatic --noinput
    }
    
    "clean" {
        Write-Host "Cleaning up..." -ForegroundColor Green
        Remove-Item -Recurse -Force .venv -ErrorAction SilentlyContinue
        Remove-Item -Force db.sqlite3 -ErrorAction SilentlyContinue
        Remove-Item -Recurse -Force media -ErrorAction SilentlyContinue
        Get-ChildItem -Recurse -Name "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
        Write-Host "Cleaned up project files." -ForegroundColor Green
    }
    
    "help" {
        Write-Host "Available commands:" -ForegroundColor Yellow
        Write-Host "  setup       - Set up virtual environment and install dependencies"
        Write-Host "  migrate     - Run database migrations"
        Write-Host "  run         - Start development server"
        Write-Host "  superuser   - Create Django superuser"
        Write-Host "  shell       - Start Django shell"
        Write-Host "  test        - Run tests"
        Write-Host "  check       - Run system checks"
        Write-Host "  testsetup   - Test the leaf disease detection setup"
        Write-Host "  collectstatic - Collect static files"
        Write-Host "  clean       - Clean up project files"
        Write-Host "  help        - Show this help message"
    }
    
    default {
        Write-Host "Unknown command: $Command" -ForegroundColor Red
        Write-Host "Use 'tasks.ps1 help' to see available commands." -ForegroundColor Yellow
    }
}
