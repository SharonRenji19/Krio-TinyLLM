# Medical Entity Database

## Overview

The Medical Entity Database is a curated collection of medical terminology used by the Medical TinyLM Explainer system for entity recognition and testing. It provides structured access to diseases, symptoms, and medical abbreviations.

## Purpose

This database serves two primary purposes:

1. **Entity Recognition**: The Query Analyzer uses this database to identify medical entities in user queries
2. **Testing**: Property-based tests use this database to generate test cases with valid medical terminology

## Database Structure

The database is stored in `src/medical_entities.json` and contains three main sections:

### 1. Diseases

Each disease entry includes:
- `name`: Primary disease name (e.g., "diabetes")
- `aliases`: Alternative names and variations (e.g., ["diabetes mellitus", "diabetic", "dm"])
- `type`: Always "disease"

**Examples:**
- Diabetes (diabetes mellitus, diabetic, dm)
- Hypertension (high blood pressure, htn, elevated blood pressure)
- Asthma (bronchial asthma, asthmatic)
- Arthritis (joint inflammation, arthritic)
- COPD (chronic obstructive pulmonary disease, chronic bronchitis, emphysema)

### 2. Symptoms

Each symptom entry includes:
- `name`: Primary symptom name (e.g., "fever")
- `aliases`: Alternative descriptions (e.g., ["high temperature", "pyrexia", "febrile"])
- `type`: Always "symptom"

**Examples:**
- Fever (high temperature, pyrexia, febrile)
- Headache (head pain, cephalgia)
- Fatigue (tiredness, exhaustion, weakness, lethargy)
- Nausea (queasiness, sick to stomach, nauseated)
- Shortness of breath (dyspnea, breathlessness, difficulty breathing, sob)

### 3. Medical Abbreviations

A dictionary mapping common medical abbreviations to their full forms:

**Examples:**
- `bp` → "blood pressure"
- `dm` → "diabetes mellitus"
- `htn` → "hypertension"
- `copd` → "chronic obstructive pulmonary disease"
- `mi` → "myocardial infarction"

## Usage

### Basic Usage

```python
from src.medical_entity_database import MedicalEntityDatabase

# Create database instance
db = MedicalEntityDatabase()

# Check if text is a disease
if db.is_disease("diabetes"):
    print("Found a disease!")

# Check if text is a symptom
if db.is_symptom("fever"):
    print("Found a symptom!")

# Expand an abbreviation
expansion = db.expand_abbreviation("BP")
print(f"BP means: {expansion}")  # Output: BP means: blood pressure

# Get entity type
entity_type = db.get_entity_type("hypertension")
print(f"Type: {entity_type}")  # Output: Type: disease
```

### Using the Global Singleton

```python
from src.medical_entity_database import get_medical_entity_database

# Get the global database instance (recommended for most use cases)
db = get_medical_entity_database()

# Use as normal
if db.is_disease("asthma"):
    print("Asthma is a disease")
```

### Query Analyzer Integration

```python
from src.medical_entity_database import get_medical_entity_database

db = get_medical_entity_database()

# Example: Extract entities from user input
user_input = "what causes diabetes and high blood pressure"
words = user_input.lower().split()

entities = []
for word in words:
    entity_type = db.get_entity_type(word)
    if entity_type:
        entities.append({
            "text": word,
            "type": entity_type
        })

print(entities)
# Output: [{'text': 'diabetes', 'type': 'disease'}]
```

### Abbreviation Expansion

```python
from src.medical_entity_database import get_medical_entity_database

db = get_medical_entity_database()

# Example: Expand abbreviations in user input
user_input = "what is BP and DM"
words = user_input.split()

expanded = []
for word in words:
    if db.is_abbreviation(word):
        expanded.append(db.expand_abbreviation(word))
    else:
        expanded.append(word)

print(" ".join(expanded))
# Output: what is blood pressure and diabetes mellitus
```

## API Reference

### MedicalEntityDatabase Class

#### Methods

- **`get_diseases() -> List[Dict]`**
  - Returns all disease entities with their names, aliases, and types

- **`get_symptoms() -> List[Dict]`**
  - Returns all symptom entities with their names, aliases, and types

- **`get_abbreviations() -> Dict[str, str]`**
  - Returns dictionary of abbreviations and their expansions

- **`get_all_disease_names() -> List[str]`**
  - Returns all disease names including aliases (lowercase)

- **`get_all_symptom_names() -> List[str]`**
  - Returns all symptom names including aliases (lowercase)

- **`expand_abbreviation(abbreviation: str) -> Optional[str]`**
  - Expands a medical abbreviation (case-insensitive)
  - Returns None if abbreviation not found

- **`is_disease(text: str) -> bool`**
  - Checks if text matches a known disease (case-insensitive)

- **`is_symptom(text: str) -> bool`**
  - Checks if text matches a known symptom (case-insensitive)

- **`is_abbreviation(text: str) -> bool`**
  - Checks if text is a known medical abbreviation (case-insensitive)

- **`get_entity_type(text: str) -> Optional[str]`**
  - Returns 'disease', 'symptom', or None (case-insensitive)

### Global Function

- **`get_medical_entity_database() -> MedicalEntityDatabase`**
  - Returns singleton instance of the database
  - Recommended for most use cases to avoid loading database multiple times

## Database Statistics

Current database contains:
- **15+ diseases** with multiple aliases each
- **20+ symptoms** with multiple aliases each
- **30+ medical abbreviations**

This provides comprehensive coverage for common medical queries and robust testing.

## Extending the Database

To add new entities, edit `src/medical_entities.json`:

### Adding a Disease

```json
{
  "name": "new_disease",
  "aliases": ["alternative_name", "another_name"],
  "type": "disease"
}
```

### Adding a Symptom

```json
{
  "name": "new_symptom",
  "aliases": ["alternative_description"],
  "type": "symptom"
}
```

### Adding an Abbreviation

```json
"abbrev": "full expansion"
```

After editing, run tests to ensure the database is still valid:

```bash
python -m pytest tests/test_medical_entity_database.py -v
```

## Requirements Validation

This database satisfies the following requirements:

- **Requirement 2.1**: Supports disease entity identification
- **Requirement 2.2**: Supports symptom entity identification
- **Requirement 6.3**: Supports medical abbreviation recognition

## Testing

Comprehensive unit tests are available in `tests/test_medical_entity_database.py`:

```bash
# Run all database tests
python -m pytest tests/test_medical_entity_database.py -v

# Run specific test
python -m pytest tests/test_medical_entity_database.py::TestMedicalEntityDatabase::test_expand_abbreviation_case_insensitive -v
```

## Notes

- All lookups are **case-insensitive** for user convenience
- The database uses a **singleton pattern** via `get_medical_entity_database()` for efficiency
- Aliases are included to handle variations in medical terminology
- The database is designed to be easily extensible for future medical terms
