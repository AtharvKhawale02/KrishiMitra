"""
Django Management Command: Dataset Management

This command provides comprehensive dataset management for the leaf disease
detection system, including PlantVillage integration and user data handling.

Usage:
    python manage.py manage_dataset --download-plantvillage
    python manage.py manage_dataset --setup-plantvillage /path/to/dataset
    python manage.py manage_dataset --stats --export-user-data
    python manage.py manage_dataset --cleanup --validate

Features:
- PlantVillage dataset download and setup
- User data collection and management
- Dataset statistics and visualization
- Data validation and cleanup
- Export capabilities for external analysis
"""

import os
import shutil
import logging
from pathlib import Path
from django.core.management.base import BaseCommand, CommandError
from django.conf import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Manage datasets for leaf disease detection training'
    
    def add_arguments(self, parser):
        """Add command-line arguments for dataset management."""
        
        # Dataset setup
        parser.add_argument(
            '--download-plantvillage',
            action='store_true',
            help='Download PlantVillage dataset automatically'
        )
        
        parser.add_argument(
            '--setup-plantvillage',
            type=str,
            default=None,
            help='Setup PlantVillage dataset from local path'
        )
        
        parser.add_argument(
            '--plantvillage-url',
            type=str,
            default='https://github.com/spMohanty/PlantVillage-Dataset/archive/master.zip',
            help='URL for PlantVillage dataset download'
        )
        
        # Data management
        parser.add_argument(
            '--stats',
            action='store_true',
            help='Display comprehensive dataset statistics'
        )
        
        parser.add_argument(
            '--validate',
            action='store_true',
            help='Validate dataset integrity and format'
        )
        
        parser.add_argument(
            '--cleanup',
            action='store_true',
            help='Clean up corrupted or invalid images'
        )
        
        # Export options
        parser.add_argument(
            '--export-user-data',
            action='store_true',
            help='Export user-uploaded data for external analysis'
        )
        
        parser.add_argument(
            '--export-format',
            choices=['csv', 'json', 'tfrecord'],
            default='csv',
            help='Export format for user data (default: csv)'
        )
        
        parser.add_argument(
            '--export-path',
            type=str,
            default='dataset_exports',
            help='Path for exported data (default: dataset_exports)'
        )
        
        # Advanced options
        parser.add_argument(
            '--balance-classes',
            action='store_true',
            help='Balance class distribution in user dataset'
        )
        
        parser.add_argument(
            '--augment-data',
            action='store_true',
            help='Generate augmented versions of user data'
        )
        
        parser.add_argument(
            '--max-samples',
            type=int,
            default=None,
            help='Limit number of samples per class'
        )
        
        parser.add_argument(
            '--verbose',
            action='store_true',
            help='Enable verbose output'
        )

    def handle(self, *args, **options):
        """Main command execution logic."""
        
        self.stdout.write(
            self.style.SUCCESS('📊 Dataset Management System')
        )
        
        # Configure verbosity
        if options['verbose']:
            logging.getLogger().setLevel(logging.DEBUG)
        
        # Import required components
        try:
            from detection.data_preprocessing import PlantVillageDataManager, LeafImagePreprocessor
            
        except ImportError as e:
            raise CommandError(f"Failed to import data components: {str(e)}")
        
        # Initialize data manager
        data_manager = PlantVillageDataManager()
        preprocessor = LeafImagePreprocessor()
        
        try:
            # Execute requested operations
            if options['download_plantvillage']:
                self._download_plantvillage(options)
            
            if options['setup_plantvillage']:
                self._setup_plantvillage(data_manager, options)
            
            if options['stats']:
                self._display_statistics(data_manager, options)
            
            if options['validate']:
                self._validate_dataset(data_manager, preprocessor, options)
            
            if options['cleanup']:
                self._cleanup_dataset(data_manager, preprocessor, options)
            
            if options['export_user_data']:
                self._export_user_data(data_manager, options)
            
            if options['balance_classes']:
                self._balance_classes(data_manager, options)
            
            if options['augment_data']:
                self._augment_data(data_manager, preprocessor, options)
                
        except Exception as e:
            self.stdout.write(
                self.style.ERROR(f'❌ Dataset management failed: {str(e)}')
            )
            raise CommandError(str(e))
        
        self.stdout.write(
            self.style.SUCCESS('✅ Dataset management completed!')
        )

    def _download_plantvillage(self, options):
        """Download PlantVillage dataset automatically."""
        
        self.stdout.write("🌐 Downloading PlantVillage dataset...")
        
        try:
            import requests
            import zipfile
            from io import BytesIO
            
        except ImportError:
            raise CommandError("requests library required for download. Install with: pip install requests")
        
        # Create download directory
        download_dir = Path('datasets') / 'plantvillage'
        download_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if already downloaded
        if (download_dir / 'PlantVillage-Dataset-master').exists():
            self.stdout.write(
                self.style.WARNING("⚠️ PlantVillage dataset already exists")
            )
            return
        
        try:
            # Download dataset
            self.stdout.write(f"Downloading from: {options['plantvillage_url']}")
            response = requests.get(options['plantvillage_url'], stream=True)
            response.raise_for_status()
            
            # Extract zip file
            self.stdout.write("Extracting dataset...")
            with zipfile.ZipFile(BytesIO(response.content)) as zip_file:
                zip_file.extractall(download_dir)
            
            self.stdout.write(
                self.style.SUCCESS(f"✅ PlantVillage dataset downloaded to: {download_dir}")
            )
            
            # Update settings
            self._update_dataset_settings(download_dir / 'PlantVillage-Dataset-master')
            
        except Exception as e:
            raise CommandError(f"Download failed: {str(e)}")

    def _setup_plantvillage(self, data_manager, options):
        """Setup PlantVillage dataset from local path."""
        
        plantvillage_path = Path(options['setup_plantvillage'])
        
        if not plantvillage_path.exists():
            raise CommandError(f"PlantVillage path not found: {plantvillage_path}")
        
        self.stdout.write(f"🔧 Setting up PlantVillage dataset from: {plantvillage_path}")
        
        try:
            # Setup dataset
            data_manager.setup_plantvillage_data(str(plantvillage_path))
            
            # Update settings
            self._update_dataset_settings(plantvillage_path)
            
            self.stdout.write(
                self.style.SUCCESS("✅ PlantVillage dataset setup completed")
            )
            
        except Exception as e:
            raise CommandError(f"Setup failed: {str(e)}")

    def _display_statistics(self, data_manager, options):
        """Display comprehensive dataset statistics."""
        
        self.stdout.write("📈 Dataset Statistics")
        self.stdout.write("="*50)
        
        try:
            # PlantVillage statistics
            pv_stats = data_manager.get_plantvillage_stats()
            if pv_stats:
                self.stdout.write("\n🌱 PlantVillage Dataset:")
                for key, value in pv_stats.items():
                    self.stdout.write(f"  {key}: {value}")
            else:
                self.stdout.write("\n⚠️ PlantVillage dataset not available")
            
            # User data statistics
            user_stats = data_manager.get_user_data_stats()
            self.stdout.write("\n👤 User Data:")
            for key, value in user_stats.items():
                self.stdout.write(f"  {key}: {value}")
            
            # Combined statistics
            combined_stats = data_manager.get_combined_stats()
            self.stdout.write("\n🔄 Combined Dataset:")
            for key, value in combined_stats.items():
                self.stdout.write(f"  {key}: {value}")
            
            # Class distribution visualization
            self._display_class_distribution(combined_stats)
            
        except Exception as e:
            self.stdout.write(
                self.style.ERROR(f"❌ Statistics generation failed: {str(e)}")
            )

    def _validate_dataset(self, data_manager, preprocessor, options):
        """Validate dataset integrity and format."""
        
        self.stdout.write("🔍 Validating dataset integrity...")
        
        validation_results = {
            'valid_images': 0,
            'corrupted_images': 0,
            'invalid_format': 0,
            'missing_labels': 0,
            'total_checked': 0
        }
        
        try:
            # Get all dataset paths
            all_paths = []
            
            # Add PlantVillage paths
            pv_paths = data_manager.get_plantvillage_image_paths()
            all_paths.extend(pv_paths)
            
            # Add user data paths
            user_paths = data_manager.get_user_image_paths()
            all_paths.extend(user_paths)
            
            # Validate each image
            for img_path in all_paths:
                validation_results['total_checked'] += 1
                
                try:
                    # Check if file exists
                    if not Path(img_path).exists():
                        validation_results['missing_labels'] += 1
                        continue
                    
                    # Try to load and process image
                    processed = preprocessor.preprocess_single_image(img_path)
                    if processed is not None:
                        validation_results['valid_images'] += 1
                    else:
                        validation_results['invalid_format'] += 1
                        
                except Exception:
                    validation_results['corrupted_images'] += 1
            
            # Display results
            self.stdout.write("\n📊 Validation Results:")
            for key, value in validation_results.items():
                self.stdout.write(f"  {key.replace('_', ' ').title()}: {value}")
            
            # Calculate health percentage
            total = validation_results['total_checked']
            valid = validation_results['valid_images']
            health_percentage = (valid / total * 100) if total > 0 else 0
            
            if health_percentage > 95:
                self.stdout.write(
                    self.style.SUCCESS(f"✅ Dataset health: {health_percentage:.1f}% (Excellent)")
                )
            elif health_percentage > 85:
                self.stdout.write(
                    self.style.WARNING(f"⚠️ Dataset health: {health_percentage:.1f}% (Good)")
                )
            else:
                self.stdout.write(
                    self.style.ERROR(f"❌ Dataset health: {health_percentage:.1f}% (Needs cleanup)")
                )
            
        except Exception as e:
            raise CommandError(f"Validation failed: {str(e)}")

    def _cleanup_dataset(self, data_manager, preprocessor, options):
        """Clean up corrupted or invalid images."""
        
        self.stdout.write("🧹 Cleaning up dataset...")
        
        cleanup_stats = {
            'files_checked': 0,
            'files_removed': 0,
            'files_repaired': 0
        }
        
        try:
            # Get user data paths (don't modify PlantVillage)
            user_paths = data_manager.get_user_image_paths()
            
            for img_path in user_paths:
                cleanup_stats['files_checked'] += 1
                
                try:
                    # Try to process image
                    processed = preprocessor.preprocess_single_image(img_path)
                    if processed is None:
                        # Remove corrupted file
                        Path(img_path).unlink()
                        cleanup_stats['files_removed'] += 1
                        logger.info(f"Removed corrupted file: {img_path}")
                        
                except Exception as e:
                    # Try to repair or remove
                    try:
                        # Attempt basic repair
                        from PIL import Image
                        img = Image.open(img_path)
                        img = img.convert('RGB')
                        img.save(img_path)
                        cleanup_stats['files_repaired'] += 1
                        logger.info(f"Repaired file: {img_path}")
                        
                    except:
                        # Remove if repair fails
                        Path(img_path).unlink()
                        cleanup_stats['files_removed'] += 1
                        logger.info(f"Removed unrepairable file: {img_path}")
            
            # Display results
            self.stdout.write("\n🧹 Cleanup Results:")
            for key, value in cleanup_stats.items():
                self.stdout.write(f"  {key.replace('_', ' ').title()}: {value}")
            
        except Exception as e:
            raise CommandError(f"Cleanup failed: {str(e)}")

    def _export_user_data(self, data_manager, options):
        """Export user-uploaded data for external analysis."""
        
        export_path = Path(options['export_path'])
        export_path.mkdir(parents=True, exist_ok=True)
        
        self.stdout.write(f"📤 Exporting user data to: {export_path}")
        
        try:
            # Get user data statistics
            user_stats = data_manager.get_user_data_stats()
            
            if options['export_format'] == 'csv':
                self._export_to_csv(data_manager, export_path, user_stats)
            elif options['export_format'] == 'json':
                self._export_to_json(data_manager, export_path, user_stats)
            elif options['export_format'] == 'tfrecord':
                self._export_to_tfrecord(data_manager, export_path, user_stats)
            
            self.stdout.write(
                self.style.SUCCESS(f"✅ Export completed: {options['export_format']} format")
            )
            
        except Exception as e:
            raise CommandError(f"Export failed: {str(e)}")

    def _balance_classes(self, data_manager, options):
        """Balance class distribution in user dataset."""
        
        self.stdout.write("⚖️ Balancing class distribution...")
        
        try:
            # Get current distribution
            stats = data_manager.get_user_data_stats()
            
            if 'class_distribution' not in stats:
                self.stdout.write("⚠️ No class distribution data available")
                return
            
            class_counts = stats['class_distribution']
            target_count = min(class_counts.values()) if options['max_samples'] is None else options['max_samples']
            
            # Balance by removing excess samples
            balanced_count = data_manager.balance_user_data(target_count)
            
            self.stdout.write(f"✅ Balanced to {target_count} samples per class")
            self.stdout.write(f"   Total samples after balancing: {balanced_count}")
            
        except Exception as e:
            raise CommandError(f"Balancing failed: {str(e)}")

    def _augment_data(self, data_manager, preprocessor, options):
        """Generate augmented versions of user data."""
        
        self.stdout.write("🔄 Augmenting user data...")
        
        try:
            # Get current user data count
            stats = data_manager.get_user_data_stats()
            original_count = stats.get('total_images', 0)
            
            # Perform augmentation
            augmented_count = data_manager.augment_user_data(
                augmentation_factor=2,  # Double the data
                preprocessor=preprocessor
            )
            
            self.stdout.write(f"✅ Augmentation completed:")
            self.stdout.write(f"   Original images: {original_count}")
            self.stdout.write(f"   Augmented images: {augmented_count}")
            self.stdout.write(f"   Total images: {original_count + augmented_count}")
            
        except Exception as e:
            raise CommandError(f"Augmentation failed: {str(e)}")

    def _update_dataset_settings(self, plantvillage_path):
        """Update Django settings with PlantVillage path."""
        
        # This is a placeholder for updating settings
        # In a real implementation, you might update a configuration file
        self.stdout.write(f"💾 Updated dataset path: {plantvillage_path}")

    def _display_class_distribution(self, stats):
        """Display class distribution in a visual format."""
        
        if 'class_distribution' not in stats:
            return
        
        self.stdout.write("\n📊 Class Distribution:")
        
        class_dist = stats['class_distribution']
        max_count = max(class_dist.values()) if class_dist else 0
        
        for class_name, count in class_dist.items():
            # Simple text-based bar chart
            bar_length = int((count / max_count) * 30) if max_count > 0 else 0
            bar = "█" * bar_length
            self.stdout.write(f"  {class_name:15} {count:6d} {bar}")

    def _export_to_csv(self, data_manager, export_path, stats):
        """Export user data to CSV format."""
        import csv
        
        csv_file = export_path / 'user_data.csv'
        
        with open(csv_file, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['image_path', 'label', 'upload_date', 'confidence'])
            
            # Write user data entries
            user_data = data_manager.get_user_data_entries()
            for entry in user_data:
                writer.writerow([
                    entry['image_path'],
                    entry['label'],
                    entry.get('upload_date', 'unknown'),
                    entry.get('confidence', 'unknown')
                ])

    def _export_to_json(self, data_manager, export_path, stats):
        """Export user data to JSON format."""
        import json
        
        json_file = export_path / 'user_data.json'
        
        export_data = {
            'statistics': stats,
            'user_data': data_manager.get_user_data_entries(),
            'export_timestamp': str(Path().cwd())
        }
        
        with open(json_file, 'w') as file:
            json.dump(export_data, file, indent=2)

    def _export_to_tfrecord(self, data_manager, export_path, stats):
        """Export user data to TensorFlow TFRecord format."""
        try:
            import tensorflow as tf
            
            tfrecord_file = export_path / 'user_data.tfrecord'
            
            with tf.io.TFRecordWriter(str(tfrecord_file)) as writer:
                user_data = data_manager.get_user_data_entries()
                for entry in user_data:
                    # Create TensorFlow example
                    example = tf.train.Example(
                        features=tf.train.Features(
                            feature={
                                'image_path': tf.train.Feature(
                                    bytes_list=tf.train.BytesList(value=[entry['image_path'].encode()])
                                ),
                                'label': tf.train.Feature(
                                    bytes_list=tf.train.BytesList(value=[entry['label'].encode()])
                                )
                            }
                        )
                    )
                    writer.write(example.SerializeToString())
                    
        except ImportError:
            raise CommandError("TensorFlow required for TFRecord export")
