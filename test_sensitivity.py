"""
Enhanced Satisfaction Test Script

This script tests the improved satisfaction detection with manual feedback.
It will show you your satisfaction score and ask you to try different expressions.
"""

import cv2
import numpy as np
import time
from microexpression_analyzer import MicroexpressionAnalyzer

def test_expression_sensitivity():
    """Test how well the system detects different expressions"""
    
    print("🎭 Expression Sensitivity Test")
    print("=" * 50)
    print("This test will help verify that the satisfaction detection")
    print("responds to your facial expressions.\n")
    
    analyzer = MicroexpressionAnalyzer()
    
    if not analyzer.start_camera():
        print("❌ Camera initialization failed")
        return
    
    print("📷 Camera ready! The test will proceed in phases:")
    print("1. Baseline establishment (60 frames)")
    print("2. Expression testing")
    print("\nPress 'q' to quit at any time\n")
    
    phase = "baseline"
    frame_count = 0
    expression_scores = {}
    current_expression = "neutral"
    expression_start_time = time.time()
    
    try:
        while True:
            ret, frame = analyzer.cap.read()
            if not ret:
                print("Error reading frame")
                break
            
            # Process frame
            annotated_frame, satisfaction, result = analyzer.process_frame(frame)
            frame_count += 1
            
            # Add phase information to display
            if phase == "baseline":
                phase_text = f"BASELINE PHASE: {analyzer.satisfaction_predictor.baseline_frames}/60"
                color = (0, 255, 255)  # Yellow
                
                if analyzer.satisfaction_predictor.baseline_established:
                    phase = "testing"
                    print("\n✅ Baseline established! Now try different expressions:")
                    print("- Try a big smile")
                    print("- Try a frown") 
                    print("- Try raising your eyebrows")
                    print("- Try opening your mouth")
                    current_expression = "smile"
                    expression_start_time = time.time()
                    
            else:  # testing phase
                elapsed = time.time() - expression_start_time
                
                if current_expression == "smile" and elapsed > 5:
                    expression_scores["smile"] = satisfaction
                    print(f"😊 Smile score: {satisfaction:.3f}")
                    current_expression = "frown"
                    expression_start_time = time.time()
                    print("Now try frowning or looking unhappy...")
                    
                elif current_expression == "frown" and elapsed > 5:
                    expression_scores["frown"] = satisfaction
                    print(f"☹️  Frown score: {satisfaction:.3f}")
                    current_expression = "eyebrows"
                    expression_start_time = time.time()
                    print("Now try raising your eyebrows (surprise)...")
                    
                elif current_expression == "eyebrows" and elapsed > 5:
                    expression_scores["eyebrows"] = satisfaction
                    print(f"😲 Eyebrow raise score: {satisfaction:.3f}")
                    current_expression = "mouth_open"
                    expression_start_time = time.time()
                    print("Now try opening your mouth wide...")
                    
                elif current_expression == "mouth_open" and elapsed > 5:
                    expression_scores["mouth_open"] = satisfaction
                    print(f"😮 Mouth open score: {satisfaction:.3f}")
                    break
                
                phase_text = f"TESTING: Try {current_expression.replace('_', ' ')}"
                color = (0, 255, 0)  # Green
            
            # Add phase text to frame
            cv2.putText(annotated_frame, phase_text, (10, annotated_frame.shape[0] - 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Add current expression instruction
            if phase == "testing":
                instruction = f"Current: {current_expression.replace('_', ' ')}"
                cv2.putText(annotated_frame, instruction, (10, annotated_frame.shape[0] - 35),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                time_left = 5 - (time.time() - expression_start_time)
                if time_left > 0:
                    cv2.putText(annotated_frame, f"Time: {time_left:.1f}s", (10, annotated_frame.shape[0] - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            cv2.imshow('Expression Sensitivity Test', annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        print(f"Error during test: {e}")
    finally:
        analyzer.stop_analysis()
    
    # Show results
    print("\n" + "=" * 50)
    print("🎯 TEST RESULTS")
    print("=" * 50)
    
    if expression_scores:
        print("Expression sensitivity results:")
        for expr, score in expression_scores.items():
            emoji = {"smile": "😊", "frown": "☹️", "eyebrows": "😲", "mouth_open": "😮"}.get(expr, "")
            print(f"  {emoji} {expr.replace('_', ' ').title()}: {score:.3f}")
        
        # Analyze sensitivity
        if len(expression_scores) >= 2:
            scores = list(expression_scores.values())
            score_range = max(scores) - min(scores)
            print(f"\nScore range: {score_range:.3f}")
            
            if score_range > 0.3:
                print("✅ GOOD: System shows high sensitivity to expressions")
            elif score_range > 0.15:
                print("⚠️  MODERATE: System shows some sensitivity to expressions")
            else:
                print("❌ LOW: System may need calibration - scores too similar")
            
            # Check if smile scored highest
            if "smile" in expression_scores and "frown" in expression_scores:
                if expression_scores["smile"] > expression_scores["frown"]:
                    print("✅ GOOD: Smile scored higher than frown")
                else:
                    print("⚠️  NOTE: Frown scored higher than smile - may need adjustment")
    else:
        print("❌ No complete expression data collected")
    
    print("\nTips for better detection:")
    print("- Ensure good lighting")
    print("- Keep face clearly visible")
    print("- Make exaggerated expressions during testing")
    print("- Stay relatively still except for the target expression")

def main():
    """Main test function"""
    print("Enhanced Microexpression Sensitivity Test")
    print("This will test if the improved algorithm detects expression changes")
    
    choice = input("\nRun expression sensitivity test? (y/n): ").strip().lower()
    
    if choice == 'y':
        test_expression_sensitivity()
    else:
        print("Test cancelled")

if __name__ == "__main__":
    main()
