"""
Module 6 Week A — Stretch: Multilingual NER Comparison

This script compares the performance of two multilingual models (spaCy and Hugging Face)
across English and Arabic climate articles. It computes entity counts, density, 
and captures examples for qualitative analysis.
"""

import pandas as pd
import spacy
from transformers import pipeline
import unicodedata

# 1. Load Models
print("Loading models... This may take a few minutes.")
# spaCy's small multilingual model (Wiki-based)
nlp_xx = spacy.load("xx_ent_wiki_sm")
# Hugging Face's XLM-RoBERTa fine-tuned for multilingual NER
hf_ner = pipeline("ner", model="Davlan/xlm-roberta-base-wikiann-ner", aggregation_strategy="simple")

def load_stretch_data(filepath="data/climate_articles.csv"):
    """Load 20 English and 20 Arabic samples for cross-lingual comparison."""
    df = pd.read_csv(filepath)
    en_sample = df[df['language'] == 'en'].head(20)
    ar_sample = df[df['language'] == 'ar'].head(20)
    return pd.concat([en_sample, ar_sample])

def map_label(label):
    """
    Maps multilingual labels to the English schema (Option B).
    Standardizes PER -> PERSON, LOC -> GPE, etc.
    """
    label = label.upper()
    mapping = {
        'PER': 'PERSON', 'PERSON': 'PERSON',
        'LOC': 'GPE', 'LOCATION': 'GPE', 'GPE': 'GPE',
        'ORG': 'ORG', 'ORGANIZATION': 'ORG',
        'MISC': 'MISC'
    }
    return mapping.get(label, 'MISC')

def run_multilingual_analysis(df):
    """Process texts through both models and collect structured results."""
    results = []
    
    for _, row in df.iterrows():
        text = unicodedata.normalize('NFC', str(row['text']))
        lang = row['language']
        word_count = len(text.split())
        
        # --- spaCy xx_ent_wiki_sm Processing ---
        doc_xx = nlp_xx(text)
        entities_xx = [(ent.text, map_label(ent.label_)) for ent in doc_xx.ents]
        
        # --- Hugging Face (XLM-RoBERTa) Processing ---
        # Note: XLM-R is better at handling Arabic morphology
        hf_output = hf_ner(text)
        entities_hf = [(ent['word'], map_label(ent['entity_group'])) for ent in hf_output]
        
        results.append({
            'id': row['id'],
            'lang': lang,
            'word_count': word_count,
            'xx_entities': entities_xx,
            'hf_entities': entities_hf
        })
    return results

def build_comparison_table(results):
    """Aggregate statistics and density metrics into a final comparison table."""
    summary_data = []
    for r in results:
        # Evaluate both models for each processed text
        for model_name, ents in [('spaCy_XX', r['xx_entities']), ('HF_XLMR', r['hf_entities'])]:
            summary_data.append({
                'Language': r['lang'],
                'Model': model_name,
                'Entity_Count': len(ents),
                'Word_Count': r['word_count'],
                'Examples': str(ents[:3]) # Capture top 3 examples for qualitative check
            })
    
    df_summary = pd.DataFrame(summary_data)
    
    # Aggregate stats by Language and Model
    comparison = df_summary.groupby(['Language', 'Model']).agg(
        Total_Entities=('Entity_Count', 'sum'),
        Avg_Entity_Density=('Entity_Count', lambda x: (x.sum() / df_summary.loc[x.index, 'Word_Count'].sum()) * 100),
        Sample_Entities=('Examples', 'first')
    ).reset_index()
    
    return comparison

if __name__ == "__main__":
    # Load dataset
    df = load_stretch_data()
    print(f"Processing {len(df)} articles (20 EN / 20 AR)...")
    
    # Run analysis
    analysis_results = run_multilingual_analysis(df)
    
    # Build and print table
    comparison_table = build_comparison_table(analysis_results)
    
    print("\n" + "="*80)
    print("MULTILINGUAL NER COMPARISON TABLE")
    print("="*80)
    print(comparison_table.to_string(index=False))
    print("="*80)
    
    # Save results for submission
    comparison_table.to_csv("ner_comparison_table.csv", index=False)
    print("\nAnalysis complete. Results saved to 'ner_comparison_table.csv'.")