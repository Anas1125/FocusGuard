import pandas as pd
import numpy as np
import time
import threading
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import os
import logging
from eye_tracker import EyeTracker
from keyboard_tracker import KeyboardTracker

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FocusTrackerApp:
    def __init__(self):
        # Initialize trackers
        self.eye_tracker = EyeTracker()
        self.keyboard_tracker = KeyboardTracker()
        
        # Initialize session variables
        self.session_start_time = None
        self.is_session_active = False
        self.focus_data = []
        
        # Initialize machine learning model
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_model_trained = False
        
        # Create directories for data and reports
        os.makedirs("data", exist_ok=True)
        os.makedirs("reports", exist_ok=True)
    
    def start_session(self):
        """Start a new focus tracking session"""
        if self.is_session_active:
            print("A session is already active. Please stop it before starting a new one.")
            return
        
        self.session_start_time = datetime.now()
        self.is_session_active = True
        self.focus_data = []
        
        # Clear previous data from trackers
        self.eye_tracker.clear_data()
        self.keyboard_tracker.clear_data()
        
        print(f"\nSession started at: {self.session_start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("Use the commands below to control tracking.")
        self._show_menu()
    
    def stop_session(self):
        """Stop the current focus tracking session"""
        if not self.is_session_active:
            print("No active session to stop.")
            return
        
        # Stop both trackers if they are running
        self.eye_tracker.stop_tracking()
        self.keyboard_tracker.stop_tracking()
        
        self.is_session_active = False
        session_end_time = datetime.now()
        
        print(f"\nSession ended at: {session_end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        duration = (session_end_time - self.session_start_time).total_seconds()
        print(f"Session duration: {duration:.2f} seconds")
        
        # Merge data from both trackers
        self._merge_tracker_data()
        
        # Train model and generate report
        try:
            self.train_model()
            self.generate_focus_report()
        except Exception as e:
            logger.error(f"Error processing session data: {e}")
    
    def start_eye_tracking(self):
        """Start eye tracking"""
        if not self.is_session_active:
            print("Please start a session first.")
            return
        
        self.eye_tracker.start_tracking()
        
        # Start a thread to periodically update focus data with keyboard speed
        def update_focus_data():
            while self.eye_tracker.is_tracking:
                time.sleep(1)  # Update every second
                if self.eye_tracker.eye_data and self.is_session_active:
                    # Get the latest eye data
                    latest_eye_data = self.eye_tracker.eye_data[-1]
                    typing_speed = self.keyboard_tracker.get_current_typing_speed()
                    
                    # Add combined data to focus_data
                    self.focus_data.append({
                        'timestamp': latest_eye_data['timestamp'],
                        'eye_focus': latest_eye_data['eye_focus'],
                        'typing_speed': typing_speed
                    })
        
        # Start the update thread
        threading.Thread(target=update_focus_data, daemon=True).start()
    
    def stop_eye_tracking(self):
        """Stop eye tracking"""
        self.eye_tracker.stop_tracking()
    
    def start_keyboard_tracking(self):
        """Start keyboard tracking"""
        if not self.is_session_active:
            print("Please start a session first.")
            return
        
        self.keyboard_tracker.start_tracking()
    
    def stop_keyboard_tracking(self):
        """Stop keyboard tracking"""
        self.keyboard_tracker.stop_tracking()
    
    def _merge_tracker_data(self):
        """Merge data from both trackers for analysis"""
        if not self.eye_tracker.eye_data and not self.keyboard_tracker.typing_data:
            print("No data collected during the session.")
            return
        
        # If we don't have focus data (could happen if only one tracker was used), create it
        if not self.focus_data:
            # Create combined data based on timestamps
            eye_data = self.eye_tracker.eye_data
            typing_data = self.keyboard_tracker.typing_data
            
            if eye_data and typing_data:
                # Create DataFrames
                eye_df = pd.DataFrame(eye_data)
                typing_df = pd.DataFrame(typing_data)
                
                # Resample both to 1-second intervals
                eye_df['datetime'] = pd.to_datetime(eye_df['timestamp'], unit='s')
                typing_df['datetime'] = pd.to_datetime(typing_df['timestamp'], unit='s')
                
                # Set datetime as index
                eye_df.set_index('datetime', inplace=True)
                typing_df.set_index('datetime', inplace=True)
                
                # Resample to 1-second intervals
                eye_resampled = eye_df.resample('1S').mean().fillna(method='ffill')
                typing_resampled = typing_df.resample('1S').mean().fillna(method='ffill')
                
                # Merge the data
                merged = pd.merge(eye_resampled, typing_resampled, left_index=True, right_index=True, how='outer')
                merged = merged.interpolate()
                
                # Convert back to the original format
                for _, row in merged.iterrows():
                    if pd.notna(row['eye_focus']):
                        self.focus_data.append({
                            'timestamp': row.name.timestamp(),
                            'eye_focus': row['eye_focus'],
                            'typing_speed': row['time_between_keys'] if pd.notna(row['time_between_keys']) else 0
                        })
    
    def train_model(self):
        """Train a machine learning model to classify focus levels"""
        # Check if we have enough data to train
        if len(self.focus_data) < 100:
            print("Not enough data to train the model. Using heuristic for focus detection.")
            return
        
        # Convert focus data to a DataFrame
        df = pd.DataFrame(self.focus_data)
        
        # Calculate time differences between data points
        df['time_diff'] = df['timestamp'].diff().fillna(0)
        
        # Create features for the model
        features = df[['eye_focus', 'typing_speed', 'time_diff']].values
        
        # Create labels (1 for focused, 0 for not focused) based on thresholds
        df['focused'] = 0
        df.loc[(df['eye_focus'] > 0.7) & (df['typing_speed'] > 30), 'focused'] = 1
        
        labels = df['focused'].values
        
        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
        
        # Train the model
        self.model.fit(X_train, y_train)
        
        # Evaluate the model
        y_pred = self.model.predict(X_test)
        print("Model Accuracy:", accuracy_score(y_test, y_pred))
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        
        self.is_model_trained = True
        
        # Save the training data for future use
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        df.to_csv(f"data/training_data_{timestamp}.csv", index=False)
        print(f"Training data saved to data/training_data_{timestamp}.csv")
    
    def generate_focus_report(self):
        """Generate a comprehensive report on focus levels during the session"""
        if not self.focus_data:
            print("No data to generate report.")
            return
        
        # Convert focus data to a DataFrame
        df = pd.DataFrame(self.focus_data)
        
        # If model is trained, predict focus levels
        if self.is_model_trained:
            # Create features for prediction
            df['time_diff'] = df['timestamp'].diff().fillna(0)
            features = df[['eye_focus', 'typing_speed', 'time_diff']].values
            
            # Predict focus levels
            df['predicted_focus'] = self.model.predict(features)
        else:
            # Use a simple heuristic for focus level
            df['predicted_focus'] = 0
            df.loc[(df['eye_focus'] > 0.7) & (df['typing_speed'] > 30), 'predicted_focus'] = 1
        
        # Calculate overall focus statistics
        total_time = df['timestamp'].max() - df['timestamp'].min()
        focused_time = df[df['predicted_focus'] == 1]['timestamp'].diff().sum()
        focus_percentage = (focused_time / total_time) * 100 if total_time > 0 else 0
        
        # Generate time-based focus analysis (1-minute intervals)
        if len(df) > 1:
            df['time_interval'] = pd.cut(df['timestamp'], 
                                         bins=np.arange(df['timestamp'].min(), df['timestamp'].max() + 60, 60),
                                         include_lowest=True)
            
            interval_focus = df.groupby(pd.Grouper(key='time_interval')).agg({
                'predicted_focus': 'mean',
                'eye_focus': 'mean',
                'typing_speed': 'mean'
            }).reset_index()
        else:
            interval_focus = pd.DataFrame()
        
        # Generate the report
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = f"reports/focus_report_{timestamp}.pdf"
        
        # Create a visualization with multiple plots
        fig = plt.figure(figsize=(15, 18))
        
        # Plot 1: Overall focus percentage
        ax1 = fig.add_subplot(321)
        ax1.pie([focus_percentage, 100 - focus_percentage], labels=['Focused', 'Not Focused'], 
                autopct='%1.1f%%', startangle=90, colors=['#4CAF50', '#FF5252'])
        ax1.set_title('Overall Focus Distribution During Session')
        
        # Plot 2: Focus over time
        ax2 = fig.add_subplot(322)
        if len(interval_focus) > 0:
            time_labels = [f"{i+1} min" for i in range(len(interval_focus))]
            ax2.plot(time_labels, interval_focus['predicted_focus'] * 100, marker='o', color='#2196F3')
            ax2.set_title('Focus Level Over Time')
            ax2.set_xlabel('Time Interval')
            ax2.set_ylabel('Focus Level (%)')
            ax2.grid(True)
        else:
            ax2.text(0.5, 0.5, 'Not enough data for time series analysis', ha='center', va='center', transform=ax2.transAxes)
            ax2.axis('off')
        
        # Plot 3: Eye focus vs typing speed
        ax3 = fig.add_subplot(323)
        scatter = ax3.scatter(df['typing_speed'], df['eye_focus'], c=df['predicted_focus'], 
                              cmap='coolwarm', alpha=0.5)
        ax3.set_title('Eye Focus vs Typing Speed')
        ax3.set_xlabel('Typing Speed (WPM)')
        ax3.set_ylabel('Eye Focus Level')
        ax3.grid(True)
        plt.colorbar(scatter, ax=ax3, label='Focused (1) / Not Focused (0)')
        
        # Plot 4: Distribution of eye focus levels
        ax4 = fig.add_subplot(324)
        ax4.hist(df['eye_focus'], bins=20, alpha=0.7, color='#9C27B0')
        ax4.set_title('Distribution of Eye Focus Levels')
        ax4.set_xlabel('Eye Focus Level')
        ax4.set_ylabel('Frequency')
        ax4.grid(True)
        
        # Plot 5: Distribution of typing speeds
        ax5 = fig.add_subplot(325)
        ax5.hist(df[df['typing_speed'] > 0]['typing_speed'], bins=20, alpha=0.7, color='#FF9800')
        ax5.set_title('Distribution of Typing Speeds')
        ax5.set_xlabel('Typing Speed (WPM)')
        ax5.set_ylabel('Frequency')
        ax5.grid(True)
        
        # Add session information
        ax6 = fig.add_subplot(326)
        ax6.axis('off')
        
        # Generate keyboard report if available
        keyboard_report = ""
        if self.keyboard_tracker.typing_data:
            keyboard_report = self.keyboard_tracker.generate_typing_report()
        
        session_info = (
            f"======= Session Report =======\n" +
            f"Session Start: {self.session_start_time.strftime('%Y-%m-%d %H:%M:%S')}\n" +
            f"Total Duration: {total_time:.2f} seconds\n" +
            f"Overall Focus Percentage: {focus_percentage:.1f}%\n" +
            f"Average Typing Speed: {df['typing_speed'].mean():.1f} WPM\n" +
            f"Average Eye Focus Level: {df['eye_focus'].mean():.3f}\n" +
            "============================\n\n" +
            keyboard_report
        )
        
        ax6.text(0.05, 0.95, session_info, ha="left", va="top", fontsize=9, family='monospace')
        
        # Save the figure
        plt.tight_layout()
        plt.savefig(report_file)
        
        # Save detailed data
        data_file = f"reports/focus_data_{timestamp}.csv"
        df.to_csv(data_file, index=False)
        
        print(f"Report generated: {report_file}")
        print(f"Detailed data saved: {data_file}")
        print(f"Overall focus percentage: {focus_percentage:.1f}%")
        
        # Show the plot
        plt.show()
    
    def _show_menu(self):
        """Show the command menu"""
        menu = """
        Available Commands:
        ------------------
        1. start-eye     - Start eye tracking
        2. stop-eye      - Stop eye tracking
        3. start-keyboard - Start keyboard tracking
        4. stop-keyboard - Stop keyboard tracking
        5. status        - Show current tracking status
        6. stop-session  - Stop the session and generate report
        7. help          - Show this menu
        """
        print(menu)
    
    def run(self):
        """Run the focus tracker application"""
        print("====================================")
        print("        Focus Tracker Application    ")
        print("====================================")
        print("This application tracks your eye movements and typing speed")
        print("to generate a report on your focus levels during your shift.")
        print("\nYou can start and stop eye tracking and keyboard tracking")
        print("independently during your session.")
        
        while True:
            print("\nType 'start' to begin a new session or 'exit' to quit.")
            command = input(">>> ").strip().lower()
            
            if command == 'exit':
                print("Thank you for using Focus Tracker! Goodbye.")
                break
            elif command == 'start':
                self.start_session()
                
                # Session command loop
                while self.is_session_active:
                    try:
                        cmd = input(">>> ").strip().lower()
                        
                        if cmd == 'start-eye':
                            self.start_eye_tracking()
                        elif cmd == 'stop-eye':
                            self.stop_eye_tracking()
                        elif cmd == 'start-keyboard':
                            self.start_keyboard_tracking()
                        elif cmd == 'stop-keyboard':
                            self.stop_keyboard_tracking()
                        elif cmd == 'status':
                            print(f"\nSession Status:")
                            print(f"- Eye tracking: {'Active' if self.eye_tracker.is_tracking else 'Inactive'}")
                            print(f"- Keyboard tracking: {'Active' if self.keyboard_tracker.is_tracking else 'Inactive'}")
                            print(f"- Collected data points: {len(self.focus_data)}")
                        elif cmd == 'stop-session':
                            self.stop_session()
                        elif cmd == 'help':
                            self._show_menu()
                        else:
                            print(f"Unknown command: {cmd}. Type 'help' to see available commands.")
                    except Exception as e:
                        logger.error(f"Error processing command: {e}")
            else:
                print(f"Unknown command: {command}. Type 'start' to begin or 'exit' to quit.")

# Main function to run the application
if __name__ == "__main__":
    try:
        app = FocusTrackerApp()
        app.run()
    except KeyboardInterrupt:
        print("\nApplication interrupted by user.")
    except Exception as e:
        logger.error(f"Application error: {e}")