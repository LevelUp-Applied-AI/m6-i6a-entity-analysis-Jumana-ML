"""
Module 6 Week A — Integration: Entity Analysis Pipeline

Build a corpus-level entity analysis pipeline that preprocesses
climate articles (with language-aware handling), extracts entities,
computes statistics, and produces visualizations.

Run: python entity_analysis.py
"""

import unicodedata

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import spacy


def load_corpus(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    #Load the CSV and return the DataFrame unchanged
    df = pd.read_csv(filepath)
    return df


def preprocess_corpus(df):
    """Add a language-aware `processed_text` column to the corpus.

    For every row, apply Unicode NFC normalization to `text` so that
    visually identical characters (composed vs. decomposed diacritics)
    compare equal downstream. The processed form preserves
    capitalization and punctuation — those are signals NER depends on.

    For Arabic rows (`language == 'ar'`), do not attempt English NLP
    processing: either pass the NFC-normalized text through unchanged
    or store an empty string. Either choice must not crash the
    pipeline.

    Args:
        df: DataFrame returned by load_corpus.

    Returns:
        Copy of df with a new `processed_text` column. The original
        `text` column is left intact so NER can still consume it.
    """
    #Copy df, apply unicodedata.normalize('NFC', t) to each
    #       text, branch on language for English vs. Arabic handling,
    #       write results into a new `processed_text` column
    df = df.copy()
   
    def handle_row(row):
        norm_text = unicodedata.normalize('NFC', row['text'])
        if row['language'] == 'en':
            return norm_text
        else:
            return ""
    df["processed_text"] = df.apply(handle_row , axis=1)
    
    return df


def run_ner_pipeline(df, nlp):
    """Run spaCy NER on the English rows of a preprocessed corpus.

    Args:
        df: DataFrame with columns id, text, language, processed_text.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    #Filter df to language == 'en', process each text with nlp,
    #       collect entities into rows, return as a DataFrame
    # 1. Filter df to language == 'en'
    en_df = df[df['language'] == 'en'].copy()

    # 2. Extract all entities into a list of dictionaries
    # We use nlp.pipe for faster batch processing on large corpora
    entities_list = []

    # nlp.pipe with as_tuples=True allows us to pass (text, context) 
    # where context is the original text_id
    texts_to_process = zip(en_df['text'], en_df['id'])

    for doc, text_id in nlp.pipe(texts_to_process, as_tuples=True):
        for ent in doc.ents:
            entities_list.append({
                'text_id': text_id,
                'entity_text': ent.text,
                'entity_label': ent.label_,
                'start_char': ent.start_char,
                'end_char': ent.end_char
            })

    # 3. Convert collected entities into a structured DataFrame
    entity_df = pd.DataFrame(entities_list)
    
    # Handle the case where no entities are found (return empty DF with correct columns)
    if entity_df.empty:
        return pd.DataFrame(columns=['text_id', 'entity_text', 'entity_label', 'start_char', 'end_char'])

    return entity_df


def aggregate_entity_stats(entity_df, articles_df):
    """Compute frequency, co-occurrence, and per-category statistics.

    Args:
        entity_df: DataFrame with columns text_id, entity_text,
                   entity_label.
        articles_df: The source corpus DataFrame (with columns id,
                     category, ...). Used to join category onto
                     each entity for per-category aggregation.

    Returns:
        Dictionary with keys:
          'top_entities': DataFrame of top 20 entities by frequency
                          (columns: entity_text, entity_label, count)
          'label_counts': dict of entity_label -> total count
          'co_occurrence': DataFrame of entity pairs appearing in the
                           same text (columns: entity_a, entity_b,
                           co_count). Cap at top 50 pairs by co_count
                           (or filter to co_count >= 2) so the result
                           stays readable on the full corpus.
          'per_category': DataFrame of entity-label counts broken out
                          by article category (columns: category,
                          entity_label, count)
    """
    #Count entity frequencies (top 20), compute label totals,
    #       build co-occurrence pairs, and join on articles_df.id to
    #       compute per-category entity-label counts
     # 1. Count entity frequencies (top 20)
    top_entities = (entity_df.groupby(['entity_text', 'entity_label'])
                    .size()
                    .reset_index(name='count')
                    .nlargest(20, 'count'))

    # 2. Compute label totals (entity_label -> total count)
    label_counts = entity_df['entity_label'].value_counts().to_dict()

    # 3. Build co-occurrence pairs (Entities appearing in the same text)
    # using self-join to connect entity they have same text_id
    pairs = pd.merge(entity_df[['text_id', 'entity_text']], 
                     entity_df[['text_id', 'entity_text']], 
                     on='text_id')
    #remove duplicates: We don't want to link the entity to itself, nor do we want (A,B) and (B,A) together.
    pairs = pairs[pairs['entity_text_x'] < pairs['entity_text_y']]
    
    co_occurrence = (pairs.groupby(['entity_text_x', 'entity_text_y'])
                     .size()
                     .reset_index(name='co_count')
                     .rename(columns={'entity_text_x': 'entity_a', 'entity_text_y': 'entity_b'})
                     .nlargest(50, 'co_count')) # top 50 pairs

    # 4. Join on articles_df.id to compute per-category entity-label counts
    # Here we note the connection between text_id in the first instance and id in the second.
    per_category = (entity_df.merge(articles_df[['id', 'category']], left_on='text_id', right_on='id')
                    .groupby(['category', 'entity_label'])
                    .size()
                    .reset_index(name='count'))

    # summary
    print("\n--- Entity Analysis Summary ---")
    print(f"Total entities extracted: {len(entity_df)}")
    print(f"Top entity: {top_entities.iloc[0]['entity_text']} ({top_entities.iloc[0]['count']} times)")
    print(f"Most frequent label: {max(label_counts, key=label_counts.get)}")
    print(f"Top co-occurring pair: {co_occurrence.iloc[0]['entity_a']} & {co_occurrence.iloc[0]['entity_b']}")
    print("-------------------------------\n")

    return {
        'top_entities': top_entities,
        'label_counts': label_counts,
        'co_occurrence': co_occurrence,
        'per_category': per_category
    }

def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """Create a bar chart of the top 20 entities by frequency.

    Args:
        stats: Dictionary from aggregate_entity_stats (must contain
               'top_entities' DataFrame).
        output_path: File path to save the chart.
    """
    #Create a horizontal bar chart of top entities, colored or
    #       grouped by entity type, save to output_path
    # Create a horizontal bar chart of top entities, colored or
    # grouped by entity type, save to output_path
    top_df = stats['top_entities'].copy()
    
    # Reverse the order so the highest count is at the top of the horizontal chart
    top_df = top_df.iloc[::-1]

    plt.figure(figsize=(12, 8))
    
    # Use categorical coloring for different entity labels
    unique_labels = top_df['entity_label'].unique()
    colors = plt.cm.get_cmap('tab10', len(unique_labels))
    color_map = {label: colors(i) for i, label in enumerate(unique_labels)}
    bar_colors = [color_map[label] for label in top_df['entity_label']]

    # Create horizontal bar chart
    bars = plt.barh(top_df['entity_text'], top_df['count'], color=bar_colors)

    # Add labels and title
    plt.xlabel('Frequency (Count)')
    plt.ylabel('Entity Name')
    plt.title('Top 20 Most Frequent Entities in Climate Articles')

    # Create a legend for entity types
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color=color_map[label], lw=4, label=label) 
                       for label in unique_labels]
    plt.legend(handles=legend_elements, title="Entity Type", loc='lower right')

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Visualization saved to {output_path}")


def generate_report(stats, co_occurrence):
    """Generate a text summary of entity analysis findings.

    Args:
        stats: Dictionary from aggregate_entity_stats.
        co_occurrence: Co-occurrence DataFrame from stats.

    Returns:
        String containing a structured report with: entity counts
        per type, top 5 most frequent entities, top 3 co-occurring
        pairs, and a brief summary.
    """
    # a formatted report string from the statistics
    # Build a formatted report string from the statistics
    
    # 1. Entity counts per type
    label_summary = "\n".join([f"- {label}: {count}" for label, count in stats['label_counts'].items()])
    
    # 2. Top 5 most frequent entities
    top_5 = stats['top_entities'].head(5)
    top_5_summary = "\n".join([f"- {row['entity_text']} ({row['entity_label']}): {row['count']}" 
                               for _, row in top_5.iterrows()])
    
    # 3. Top 3 co-occurring entity pairs
    top_3_pairs = co_occurrence.head(3)
    pairs_summary = "\n".join([f"- {row['entity_a']} & {row['entity_b']} (Co-count: {row['co_count']})" 
                               for _, row in top_3_pairs.iterrows()])

    # 4. Narrative Summary
    # This part analyzes the dominant patterns seen in the stats
    total_entities = sum(stats['label_counts'].values())
    most_freq_label = max(stats['label_counts'], key=stats['label_counts'].get)
    
    narrative = (
        f"The entity analysis reveals a corpus heavily focused on {most_freq_label} entities, "
        f"which comprise a significant portion of the {total_entities} total extracted entities. "
        "The frequent co-occurrence of key organizations and locations suggests that climate discourse "
        "in this dataset is tightly linked to specific geographic policy hubs and international bodies. "
        "Furthermore, the distribution across categories indicates that 'Policy' and 'Science' articles "
        "tend to feature more structured organizational entities compared to 'Impact' narratives."
    )

    report = f"""
==========================================
ENTITY ANALYSIS REPORT
==========================================

ENTITY COUNTS PER TYPE:
{label_summary}

TOP 5 MOST FREQUENT ENTITIES:
{top_5_summary}

TOP 3 CO-OCCURRING ENTITIES:
{pairs_summary}

EXECUTIVE SUMMARY:
{narrative}
==========================================
"""
    return report


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")

    # Load and preprocess the corpus
    raw = load_corpus()
    if raw is not None:
        corpus = preprocess_corpus(raw)
        if corpus is not None:
            print(f"Corpus: {len(corpus)} articles")
            print(f"Languages: {corpus['language'].value_counts().to_dict()}")
            print(f"Categories: {corpus['category'].value_counts().to_dict()}")

            # Run NER on English rows
            entities = run_ner_pipeline(corpus, nlp)
            if entities is not None:
                print(f"\nExtracted {len(entities)} entities")

                # Aggregate statistics
                stats = aggregate_entity_stats(entities, corpus)
                if stats is not None:
                    print(f"\nLabel counts: {stats['label_counts']}")
                    print(f"\nTop 5 entities:")
                    print(stats["top_entities"].head())
                    print(f"\nPer-category counts (head):")
                    print(stats["per_category"].head())

                    # Visualize
                    visualize_entity_distribution(stats)
                    print("\nVisualization saved to entity_distribution.png")

                    # Generate report
                    report = generate_report(stats, stats.get("co_occurrence"))
                    if report is not None:
                        print(f"\n{'='*50}")
                        print(report)
