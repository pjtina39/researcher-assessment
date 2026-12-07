import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from textblob import TextBlob
import re

# Load and prepare data
def load_and_prepare_data(file_path):
    """
    Load data from a JSONL file and prepare it by combining 'title' and 'content' 
    into a single text column, removing punctuation, and converting text to lowercase.

    Args:
        file_path (str): Path to the JSONL file.

    Returns:
        pd.DataFrame: Processed DataFrame with a 'combined_text' column.
    """
    df = pd.read_json(file_path, lines=True)
    
    # Basic cleaning
    df['combined_text'] = df['title'] + ' ' + df['content']
    df['combined_text'] = df['combined_text'].apply(lambda x: re.sub(r'[^\w\s]', '', str(x).lower()))
    
    return df

# Load datasets
nasa_df = load_and_prepare_data("../data/signal-1m-nasa.jsonl")
vw_df = load_and_prepare_data("../data/signal-1m-vw_volkswagen.jsonl")

def extract_features(df):
    """
    Extract TF-IDF features, sentiment scores, and source counts for the dataset.

    Args:
        df (pd.DataFrame): Input DataFrame.

    Returns:
        tuple: Processed DataFrame, TF-IDF matrix, and TF-IDF vectorizer.
    """
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(df['combined_text'])
    
    # Sentiment Analysis
    df['sentiment'] = df['combined_text'].apply(
        lambda x: TextBlob(str(x)).sentiment.polarity
    )
    
    # Source counting
    df['source_count'] = df.groupby('source')['source'].transform('count')
    
    return df, tfidf_matrix, vectorizer

# Process datasets
nasa_df, nasa_tfidf, nasa_vectorizer = extract_features(nasa_df)
vw_df, vw_tfidf, vw_vectorizer = extract_features(vw_df)

def cluster_and_analyze(df, tfidf_matrix, vectorizer, n_clusters=2): #chose no.of clusters is 2 after evaluting clustering
    """
    Perform KMeans clustering and analyze clusters to extract insights.

    Args:
        df (pd.DataFrame): Input DataFrame.
        tfidf_matrix (sparse matrix): TF-IDF feature matrix.
        vectorizer (TfidfVectorizer): TF-IDF vectorizer.
        n_clusters (int, optional): Number of clusters. Defaults to 2.

    Returns:
        tuple: DataFrame with cluster labels and a list of cluster insights.
    """
    # Perform clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df['cluster'] = kmeans.fit_predict(tfidf_matrix)
    
    # Analyze clusters
    cluster_insights = []
    for i in range(n_clusters):
        cluster_data = df[df['cluster'] == i]
        
        # Get key terms
        cluster_center = kmeans.cluster_centers_[i]
        top_terms_idx = cluster_center.argsort()[-5:][::-1]
        top_terms = [vectorizer.get_feature_names_out()[idx] for idx in top_terms_idx]
        
        insights = {
            'cluster_id': i,
            'size': len(cluster_data),
            'avg_sentiment': cluster_data['sentiment'].mean(),
            'sources': cluster_data['source'].value_counts().to_dict(),
            'top_terms': top_terms
        }
        cluster_insights.append(insights)
    
    return df, cluster_insights

# Analyze both datasets
nasa_results, nasa_insights = cluster_and_analyze(nasa_df, nasa_tfidf, nasa_vectorizer)
vw_results, vw_insights = cluster_and_analyze(vw_df, vw_tfidf, vw_vectorizer)

def generate_report(df, insights):
    """
    Generate a report for the dataset with sentiment and cluster analysis.

    Args:
        df (pd.DataFrame): Input DataFrame with clustering information.
        insights (list): List of cluster insights.

    Returns:
        None
    """
    print("## Dataset Overview")
    print(f"Total articles: {len(df)}")
    print(f"Unique sources: {df['source'].nunique()}")
    print(f"\nSentiment Distribution:")
    print(f"Positive: {len(df[df['sentiment'] > 0])}")
    print(f"Negative: {len(df[df['sentiment'] < 0])}")
    print(f"Neutral: {len(df[df['sentiment'] == 0])}")
    
    print("\n## Cluster Analysis")
    for cluster in insights:
        print(f"\nCluster {cluster['cluster_id']}:")
        print(f"Size: {cluster['size']}")
        print(f"Average Sentiment: {cluster['avg_sentiment']:.2f}")
        print(f"Key Terms: {', '.join(cluster['top_terms'])}")
        print(f"Top Sources: {dict(sorted(cluster['sources'].items(), key=lambda x: x[1], reverse=True)[:3])}")

# Generate reports
print("NASA Dataset Analysis")
generate_report(nasa_results, nasa_insights)
print("\nVolkswagen Dataset Analysis")
generate_report(vw_results, vw_insights)


def save_top_articles(df, insights, filename):
    """
    Save top articles with extreme sentiment from the highest and lowest sentiment clusters.

    Args:
        df (pd.DataFrame): DataFrame with clustering information.
        insights (list): List of cluster insights.
        filename (str): Path to save the CSV file.

    Returns:
        pd.DataFrame: DataFrame with top articles from extreme clusters.
    """
    # Sort clusters by average sentiment
    sorted_clusters = sorted(insights, key=lambda x: x['avg_sentiment'])
    lowest_cluster = sorted_clusters[0]['cluster_id']
    highest_cluster = sorted_clusters[-1]['cluster_id']
    
    def get_top_articles(cluster_id):
        # Get cluster data
        cluster_df = df[df['cluster'] == cluster_id]
        
        # Get top source
        top_source = cluster_df['source'].value_counts().index[0]
        
        # Get 3 articles from top source
        articles = cluster_df[cluster_df['source'] == top_source].nlargest(3, 'sentiment')
        
        # Select relevant columns
        return articles[['title', 'content', 'source', 'sentiment', 'cluster']]
    
    # Get articles from both clusters
    lowest_articles = get_top_articles(lowest_cluster)
    highest_articles = get_top_articles(highest_cluster)
    
    # Combine and save to CSV
    result_df = pd.concat([highest_articles, lowest_articles])
    result_df.to_csv(filename, index=False)
    
    return result_df

# Get extreme sentiment articles for both datasets
nasa_extremes = save_top_articles(nasa_results, nasa_insights, '../output/nasa_top_articles.csv')
vw_extremes = save_top_articles(vw_results, vw_insights, '../output/volkswagen_top_articles.csv')
