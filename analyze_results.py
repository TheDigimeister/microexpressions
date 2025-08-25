"""
Data Analysis Script for Microexpression Results

Analyzes and visualizes saved satisfaction analysis data.
"""

import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from datetime import datetime
import os
import glob

def load_analysis_data(filename=None):
    """Load analysis data from JSON file"""
    if filename is None:
        # Find the most recent analysis file
        files = glob.glob("satisfaction_analysis_*.json")
        if not files:
            print("No analysis files found.")
            return None
        filename = max(files, key=os.path.getctime)
        print(f"Loading most recent file: {filename}")
    
    try:
        with open(filename, 'r') as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def plot_satisfaction_timeline(data):
    """Plot satisfaction over time"""
    if not data or 'detailed_results' not in data:
        print("No detailed results to plot")
        return
    
    results = data['detailed_results']
    
    # Extract satisfaction scores and timestamps
    satisfactions = [r['satisfaction_score'] for r in results]
    timestamps = [datetime.fromisoformat(r['timestamp'].replace('Z', '+00:00')) if 'T' in r['timestamp'] else datetime.now() for r in results]
    
    # Create the plot
    plt.figure(figsize=(12, 6))
    plt.plot(timestamps, satisfactions, 'b-', linewidth=1, alpha=0.7, label='Satisfaction Score')
    
    # Add smoothed trend line
    if len(satisfactions) > 10:
        window_size = min(30, len(satisfactions) // 10)
        smoothed = pd.Series(satisfactions).rolling(window=window_size, center=True).mean()
        plt.plot(timestamps, smoothed, 'r-', linewidth=2, label=f'Trend (window={window_size})')
    
    # Add satisfaction level zones
    plt.axhspan(0.0, 0.3, alpha=0.2, color='red', label='Low Satisfaction')
    plt.axhspan(0.3, 0.5, alpha=0.2, color='orange', label='Moderate Satisfaction')
    plt.axhspan(0.5, 0.7, alpha=0.2, color='yellow', label='Good Satisfaction')
    plt.axhspan(0.7, 1.0, alpha=0.2, color='green', label='High Satisfaction')
    
    plt.xlabel('Time')
    plt.ylabel('Satisfaction Score')
    plt.title('Satisfaction Analysis Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def plot_satisfaction_distribution(data):
    """Plot satisfaction score distribution"""
    if not data or 'detailed_results' not in data:
        print("No detailed results to plot")
        return
    
    results = data['detailed_results']
    satisfactions = [r['satisfaction_score'] for r in results]
    
    plt.figure(figsize=(10, 6))
    
    # Histogram
    plt.subplot(1, 2, 1)
    plt.hist(satisfactions, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.axvline(np.mean(satisfactions), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(satisfactions):.3f}')
    plt.axvline(np.median(satisfactions), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(satisfactions):.3f}')
    plt.xlabel('Satisfaction Score')
    plt.ylabel('Frequency')
    plt.title('Satisfaction Score Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Box plot
    plt.subplot(1, 2, 2)
    plt.boxplot(satisfactions, vert=True, patch_artist=True, 
                boxprops=dict(facecolor='lightblue', alpha=0.7))
    plt.ylabel('Satisfaction Score')
    plt.title('Satisfaction Score Box Plot')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def analyze_satisfaction_patterns(data):
    """Analyze patterns in satisfaction data"""
    if not data or 'detailed_results' not in data:
        print("No detailed results to analyze")
        return
    
    results = data['detailed_results']
    satisfactions = [r['satisfaction_score'] for r in results]
    
    # Basic statistics
    print("\n" + "="*50)
    print("SATISFACTION ANALYSIS REPORT")
    print("="*50)
    
    print(f"Total frames analyzed: {len(satisfactions)}")
    print(f"Analysis duration: {len(satisfactions) / 30:.1f} seconds (assuming 30 FPS)")
    
    print(f"\nSatisfaction Statistics:")
    print(f"  Mean: {np.mean(satisfactions):.3f}")
    print(f"  Median: {np.median(satisfactions):.3f}")
    print(f"  Standard Deviation: {np.std(satisfactions):.3f}")
    print(f"  Minimum: {np.min(satisfactions):.3f}")
    print(f"  Maximum: {np.max(satisfactions):.3f}")
    
    # Satisfaction level breakdown
    low = sum(1 for s in satisfactions if s < 0.3)
    moderate = sum(1 for s in satisfactions if 0.3 <= s < 0.5)
    good = sum(1 for s in satisfactions if 0.5 <= s < 0.7)
    high = sum(1 for s in satisfactions if s >= 0.7)
    
    total = len(satisfactions)
    print(f"\nSatisfaction Level Breakdown:")
    print(f"  Low (0.0-0.3): {low} frames ({low/total*100:.1f}%)")
    print(f"  Moderate (0.3-0.5): {moderate} frames ({moderate/total*100:.1f}%)")
    print(f"  Good (0.5-0.7): {good} frames ({good/total*100:.1f}%)")
    print(f"  High (0.7-1.0): {high} frames ({high/total*100:.1f}%)")
    
    # Trend analysis
    if len(satisfactions) >= 10:
        # Calculate trend using linear regression
        x = np.arange(len(satisfactions))
        slope, intercept = np.polyfit(x, satisfactions, 1)
        
        print(f"\nTrend Analysis:")
        if slope > 0.001:
            print(f"  Overall trend: INCREASING (slope: {slope:.6f})")
        elif slope < -0.001:
            print(f"  Overall trend: DECREASING (slope: {slope:.6f})")
        else:
            print(f"  Overall trend: STABLE (slope: {slope:.6f})")
    
    # Variability analysis
    if len(satisfactions) >= 30:
        rolling_std = pd.Series(satisfactions).rolling(window=30).std().dropna()
        avg_variability = np.mean(rolling_std)
        
        print(f"\nVariability Analysis:")
        print(f"  Average variability (30-frame window): {avg_variability:.3f}")
        if avg_variability > 0.1:
            print("  High variability - satisfaction changes frequently")
        elif avg_variability > 0.05:
            print("  Moderate variability - some satisfaction fluctuation")
        else:
            print("  Low variability - consistent satisfaction level")

def export_summary_report(data, filename=None):
    """Export a summary report to text file"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"satisfaction_report_{timestamp}.txt"
    
    with open(filename, 'w') as f:
        f.write("MICROEXPRESSION SATISFACTION ANALYSIS REPORT\n")
        f.write("="*50 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        if data and 'summary' in data:
            summary = data['summary']
            f.write("SUMMARY STATISTICS:\n")
            f.write(f"Total frames: {summary.get('total_frames', 'N/A')}\n")
            f.write(f"Average satisfaction: {summary.get('average_satisfaction', 'N/A'):.3f}\n")
            f.write(f"Min satisfaction: {summary.get('min_satisfaction', 'N/A'):.3f}\n")
            f.write(f"Max satisfaction: {summary.get('max_satisfaction', 'N/A'):.3f}\n")
            f.write(f"Standard deviation: {summary.get('satisfaction_std', 'N/A'):.3f}\n")
        
        f.write("\nRecommendations:\n")
        if data and 'summary' in data:
            avg_sat = data['summary'].get('average_satisfaction', 0.5)
            if avg_sat < 0.3:
                f.write("- Low satisfaction detected. Consider environmental improvements.\n")
            elif avg_sat < 0.5:
                f.write("- Moderate satisfaction. Room for improvement in comfort/engagement.\n")
            elif avg_sat < 0.7:
                f.write("- Good satisfaction levels. Minor optimizations may help.\n")
            else:
                f.write("- High satisfaction detected. Current conditions are optimal.\n")
    
    print(f"Summary report exported to: {filename}")

def main():
    """Main function for data analysis"""
    print("Microexpression Data Analysis Tool")
    print("="*40)
    
    # List available files
    files = glob.glob("satisfaction_analysis_*.json")
    if not files:
        print("No analysis files found in current directory.")
        return
    
    print(f"Found {len(files)} analysis file(s):")
    for i, file in enumerate(files, 1):
        print(f"  {i}. {file}")
    
    print("\nOptions:")
    print("1. Analyze most recent file")
    print("2. Choose specific file")
    print("3. Exit")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    data = None
    if choice == '1':
        data = load_analysis_data()
    elif choice == '2':
        try:
            file_num = int(input(f"Enter file number (1-{len(files)}): ")) - 1
            if 0 <= file_num < len(files):
                data = load_analysis_data(files[file_num])
            else:
                print("Invalid file number")
                return
        except ValueError:
            print("Invalid input")
            return
    elif choice == '3':
        return
    else:
        print("Invalid choice")
        return
    
    if not data:
        return
    
    # Perform analysis
    analyze_satisfaction_patterns(data)
    
    # Ask for visualizations
    print("\nGenerate visualizations?")
    viz_choice = input("Enter 'y' for yes, 'n' for no: ").strip().lower()
    
    if viz_choice == 'y':
        try:
            plot_satisfaction_timeline(data)
            plot_satisfaction_distribution(data)
        except Exception as e:
            print(f"Error generating plots: {e}")
            print("Make sure matplotlib is installed: pip install matplotlib")
    
    # Ask for report export
    print("\nExport summary report?")
    export_choice = input("Enter 'y' for yes, 'n' for no: ").strip().lower()
    
    if export_choice == 'y':
        export_summary_report(data)

if __name__ == "__main__":
    main()
