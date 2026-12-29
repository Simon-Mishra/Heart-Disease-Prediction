"""Runs the whole project in order: Part 1 -> Part 2 -> Part 3."""
import part1_preprocessing
import part2_model_training
import part3_comparison

if __name__ == "__main__":
    print("\n########## PART 1: PREPROCESSING & EDA ##########\n")
    part1_preprocessing.main()
    print("\n########## PART 2: MODEL TRAINING ##########\n")
    part2_model_training.main()
    print("\n########## PART 3: COMPARISON & RESULTS ##########\n")
    part3_comparison.main()
    print("\nDone. Open the outputs/ folder for graphs and results.")
    print("To try the user interface: python app_ui.py")
