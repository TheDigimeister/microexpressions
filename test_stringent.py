"""
Stringent Satisfaction Test Script

Tests the updated satisfaction algorithm that makes high satisfaction harder 
to achieve and low satisfaction easier to trigger.
"""

import cv2
import numpy as np
import time
from microexpression_analyzer import MicroexpressionAnalyzer

def test_stringent_satisfaction():
    """Test the stringent satisfaction detection"""
    
    print("🎯 Stringent Satisfaction Test")
    print("=" * 50)
    print("This test validates the updated satisfaction algorithm:")
    print("- High satisfaction (>0.7) should be RARE and require clear positive expressions")
    print("- Low satisfaction (<0.35) should be EASIER to trigger with negative expressions")
    print("- Most scores should fall in the 0.3-0.6 range")
    print("- Baseline should start around 0.4 (slightly pessimistic)")
    print()
    
    analyzer = MicroexpressionAnalyzer()
    
    if not analyzer.start_camera():
        print("❌ Camera initialization failed")
        return
    
    print("📷 Camera ready! Test phases:")
    print("1. Baseline establishment (60 frames) - should hover around 0.4")
    print("2. Neutral expression test - should stay 0.3-0.5")
    print("3. Clear smile test - should reach 0.6+ only with strong smile")
    print("4. Frown test - should drop to 0.2-0.35")
    print()
    print("Press 'q' to quit, 'r' to reset baseline")
    
    phase = "baseline"
    frame_count = 0
    scores_by_phase = {"baseline": [], "neutral": [], "smile": [], "frown": []}
    phase_start_time = time.time()
    
    try:
        while True:
            ret, frame = analyzer.cap.read()
            if not ret:
                print("Error reading frame")
                break
            
            # Process frame
            annotated_frame, satisfaction, result = analyzer.process_frame(frame)
            frame_count += 1
            elapsed = time.time() - phase_start_time
            
            # Phase management
            if phase == "baseline":
                scores_by_phase["baseline"].append(satisfaction)
                
                if analyzer.satisfaction_predictor.baseline_established:
                    phase = "neutral"
                    phase_start_time = time.time()
                    print(f"\n✅ Baseline established! Average: {np.mean(scores_by_phase['baseline']):.3f}")
                    print("Now maintain a NEUTRAL expression for 10 seconds...")
                    
            elif phase == "neutral" and elapsed > 10:
                scores_by_phase["neutral"].append(satisfaction)
                
                if elapsed > 10:
                    phase = "smile"
                    phase_start_time = time.time()
                    avg_neutral = np.mean(scores_by_phase["neutral"][-30:])  # Last 30 frames
                    print(f"Neutral phase average: {avg_neutral:.3f}")
                    print("Now give your BIGGEST, most genuine SMILE for 10 seconds...")
                    
            elif phase == "smile":
                scores_by_phase["smile"].append(satisfaction)
                
                if elapsed > 10:
                    phase = "frown"
                    phase_start_time = time.time()
                    avg_smile = np.mean(scores_by_phase["smile"][-30:])  # Last 30 frames
                    max_smile = max(scores_by_phase["smile"][-30:])
                    print(f"Smile phase - Average: {avg_smile:.3f}, Peak: {max_smile:.3f}")
                    print("Now FROWN or look unhappy for 10 seconds...")
                    
            elif phase == "frown":
                scores_by_phase["frown"].append(satisfaction)
                
                if elapsed > 10:
                    avg_frown = np.mean(scores_by_phase["frown"][-30:])  # Last 30 frames
                    min_frown = min(scores_by_phase["frown"][-30:])
                    print(f"Frown phase - Average: {avg_frown:.3f}, Lowest: {min_frown:.3f}")
                    break
            
            # Add phase information to display
            phase_text = f"PHASE: {phase.upper()}"
            if phase != "baseline":
                time_left = max(0, 10 - elapsed)
                phase_text += f" - {time_left:.1f}s left"
            
            cv2.putText(annotated_frame, phase_text, (10, annotated_frame.shape[0] - 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Add current score
            score_text = f"Current Score: {satisfaction:.3f}"
            color = (0, 255, 0) if satisfaction > 0.7 else (0, 255, 255) if satisfaction > 0.5 else (0, 165, 255) if satisfaction > 0.35 else (0, 0, 255)
            cv2.putText(annotated_frame, score_text, (10, annotated_frame.shape[0] - 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Add instructions
            if phase == "neutral":
                instruction = "Keep NEUTRAL expression"
            elif phase == "smile":
                instruction = "SMILE as big as you can!"
            elif phase == "frown":
                instruction = "FROWN or look unhappy"
            else:
                instruction = "Establishing baseline..."
            
            cv2.putText(annotated_frame, instruction, (10, annotated_frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Stringent Satisfaction Test', annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                # Reset baseline
                analyzer.satisfaction_predictor.baseline_established = False
                analyzer.satisfaction_predictor.baseline_frames = 0
                analyzer.satisfaction_predictor.baseline_features = None
                phase = "baseline"
                phase_start_time = time.time()
                print("Baseline reset!")
                
    except Exception as e:
        print(f"Error during test: {e}")
    finally:
        analyzer.stop_analysis()
    
    # Analyze results
    print("\n" + "=" * 60)
    print("🎯 STRINGENT SATISFACTION TEST RESULTS")
    print("=" * 60)
    
    if scores_by_phase["baseline"]:
        baseline_avg = np.mean(scores_by_phase["baseline"])
        print(f"📊 Baseline Average: {baseline_avg:.3f} (should be ~0.4)")
        
    if scores_by_phase["neutral"]:
        neutral_avg = np.mean(scores_by_phase["neutral"])
        neutral_std = np.std(scores_by_phase["neutral"])
        print(f"😐 Neutral Average: {neutral_avg:.3f} ± {neutral_std:.3f} (should be 0.3-0.5)")
        
    if scores_by_phase["smile"]:
        smile_avg = np.mean(scores_by_phase["smile"])
        smile_max = max(scores_by_phase["smile"])
        smile_min = min(scores_by_phase["smile"])
        print(f"😊 Smile - Avg: {smile_avg:.3f}, Peak: {smile_max:.3f}, Range: {smile_min:.3f}-{smile_max:.3f}")
        
    if scores_by_phase["frown"]:
        frown_avg = np.mean(scores_by_phase["frown"])
        frown_min = min(scores_by_phase["frown"])
        frown_max = max(scores_by_phase["frown"])
        print(f"☹️  Frown - Avg: {frown_avg:.3f}, Lowest: {frown_min:.3f}, Range: {frown_min:.3f}-{frown_max:.3f}")
    
    # Validation checks
    print(f"\n🔍 VALIDATION RESULTS:")
    
    success_criteria = []
    
    # Check baseline is pessimistic
    if scores_by_phase["baseline"]:
        baseline_check = 0.35 <= baseline_avg <= 0.45
        success_criteria.append(("Baseline pessimistic (0.35-0.45)", baseline_check))
        print(f"  ✅ Baseline pessimistic: {baseline_check} ({baseline_avg:.3f})")
    
    # Check neutral is reasonable
    if scores_by_phase["neutral"]:
        neutral_check = 0.3 <= neutral_avg <= 0.5
        success_criteria.append(("Neutral reasonable (0.3-0.5)", neutral_check))
        print(f"  ✅ Neutral reasonable: {neutral_check} ({neutral_avg:.3f})")
    
    # Check smile achieves higher satisfaction
    if scores_by_phase["smile"] and scores_by_phase["neutral"]:
        smile_higher = smile_avg > neutral_avg + 0.1
        success_criteria.append(("Smile > Neutral + 0.1", smile_higher))
        print(f"  ✅ Smile higher than neutral: {smile_higher} ({smile_avg:.3f} vs {neutral_avg:.3f})")
        
        # Check if high satisfaction is achievable but not too easy
        high_satisfaction_achievable = smile_max >= 0.7  # Should be able to reach light green
        high_satisfaction_reasonable = smile_max < 0.9   # But not too easily hit maximum
        success_criteria.append(("High satisfaction achievable (peak >= 0.7)", high_satisfaction_achievable))
        success_criteria.append(("High satisfaction not too easy (peak < 0.9)", high_satisfaction_reasonable))
        print(f"  ✅ High satisfaction achievable: {high_satisfaction_achievable} (peak: {smile_max:.3f})")
        print(f"  ✅ High satisfaction reasonable: {high_satisfaction_reasonable} (peak: {smile_max:.3f})")
    
    # Check frown achieves lower satisfaction
    if scores_by_phase["frown"] and scores_by_phase["neutral"]:
        frown_lower = frown_avg < neutral_avg - 0.1
        success_criteria.append(("Frown < Neutral - 0.1", frown_lower))
        print(f"  ✅ Frown lower than neutral: {frown_lower} ({frown_avg:.3f} vs {neutral_avg:.3f})")
        
        # Check if low satisfaction is easier to achieve
        low_satisfaction_easy = frown_min < 0.3
        success_criteria.append(("Low satisfaction easy (min < 0.3)", low_satisfaction_easy))
        print(f"  ✅ Low satisfaction achievable: {low_satisfaction_easy} (min: {frown_min:.3f})")
    
    # Overall assessment
    passed_criteria = sum(1 for _, passed in success_criteria if passed)
    total_criteria = len(success_criteria)
    
    print(f"\n🎯 OVERALL RESULT: {passed_criteria}/{total_criteria} criteria passed")
    
    if passed_criteria == total_criteria:
        print("🎉 EXCELLENT! Stringent satisfaction algorithm working perfectly!")
    elif passed_criteria >= total_criteria * 0.8:
        print("✅ GOOD! Algorithm mostly working as intended with minor issues.")
    elif passed_criteria >= total_criteria * 0.6:
        print("⚠️  MODERATE! Algorithm needs some adjustment.")
    else:
        print("❌ NEEDS WORK! Algorithm requires significant adjustment.")
    
    print(f"\nKey insights:")
    print(f"- High satisfaction (>0.75) should be achievable with genuine smiles - achieved: {smile_max > 0.75 if scores_by_phase['smile'] else 'N/A'}")
    print(f"- Low satisfaction (<0.35) should be accessible - achieved: {frown_min < 0.35 if scores_by_phase['frown'] else 'N/A'}")
    print(f"- System should be more pessimistic than optimistic but allow for positive recognition")

def main():
    """Main test function"""
    print("Stringent Satisfaction Algorithm Test")
    print("This validates the updated algorithm that makes high satisfaction harder")
    
    choice = input("\nRun stringent satisfaction test? (y/n): ").strip().lower()
    
    if choice == 'y':
        test_stringent_satisfaction()
    else:
        print("Test cancelled")

if __name__ == "__main__":
    main()
