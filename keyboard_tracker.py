import keyboard
import time
import threading

class KeyboardTracker:
    def __init__(self):
        # Initialize keyboard tracking variables
        self.typing_data = []
        self.words = []
        self.last_key_time = None
        self.current_word = ""
        self.is_tracking = False
        self.tracking_thread = None
        
    def start_tracking(self):
        """Start tracking keyboard input and typing speed"""
        if self.is_tracking:
            print("Keyboard tracking is already running.")
            return
            
        self.is_tracking = True
        self.last_key_time = time.time()
        
        self.tracking_thread = threading.Thread(target=self._track_keyboard)
        self.tracking_thread.daemon = True
        self.tracking_thread.start()
        print("Keyboard tracking started. Type normally. Press 'ESC' to stop.")
        
    def stop_tracking(self):
        """Stop tracking keyboard input"""
        self.is_tracking = False
        
        # Wait for the tracking thread to finish
        if self.tracking_thread and self.tracking_thread.is_alive():
            self.tracking_thread.join(timeout=1.0)
        
        print("Keyboard tracking stopped.")
        
    def _track_keyboard(self):
        """Track keyboard input and calculate typing speed"""
        while self.is_tracking:
            try:
                event = keyboard.read_event(suppress=False)  # Don't suppress key events
                
                if event.event_type == keyboard.KEY_DOWN:
                    current_time = time.time()
                    key = event.name
                    
                    # Calculate time between keystrokes
                    if self.last_key_time is not None:
                        time_between_keys = current_time - self.last_key_time
                        
                        # Record typing data
                        self.typing_data.append({
                            'timestamp': current_time,
                            'key': key,
                            'time_between_keys': time_between_keys
                        })
                    
                    self.last_key_time = current_time
                    
                    # Track words (consider space as word separator)
                    if key == ['space','entre','tab']:
                        if self.current_word:
                            self.words.append(self.current_word)
                            self.current_word = ""
                    elif len(key) == 1 and key.isprintable():
                        self.current_word += key
                    
                    # Exit if ESC is pressed
                    if key == 'esc':
                        self.is_tracking = False
                        # Make sure to add the last word if there is one
                        if self.current_word:
                            self.words.append(self.current_word)
                        break
            except Exception as e:
                print(f"Error tracking keyboard: {e}")
                break
    
    def get_current_typing_speed(self):
        """Calculate current typing speed in words per minute (WPM)"""
        if len(self.typing_data) < 10:  # Not enough data yet
            return 0
        
        # Calculate average time between keystrokes in the last 10 strokes
        recent_times = [entry['time_between_keys'] for entry in self.typing_data[-10:]]
        avg_time = sum(recent_times) / len(recent_times)
        
        # Convert to words per minute (assuming average word length of 5 characters)
        if avg_time > 0:
            wpm = (60 / (avg_time * 5))  # 5 characters per word on average
            return min(wpm, 200)  # Cap at 200 WPM
        else:
            return 0
    
    def get_typing_data(self):
        """Get all collected typing data"""
        return self.typing_data
    
    def get_words(self):
        """Get all collected words"""
        return self.words
    
    def generate_typing_report(self):
        """Generate a summary report of typing activity"""
        if not self.typing_data:
            return "No typing data available."
        
        # Calculate metrics
        total_keys = len(self.typing_data)
        total_words = len(self.words)
        total_time = self.typing_data[-1]['timestamp'] - self.typing_data[0]['timestamp'] if total_keys > 1 else 0
        
        # Calculate average time between keys
        avg_time_between_keys = sum([entry['time_between_keys'] for entry in self.typing_data]) / len(self.typing_data) if total_keys > 0 else 0
        
        # Calculate words per minute
        wpm = self.get_current_typing_speed()
        
        # Calculate most common keys
        key_counts = {}
        for entry in self.typing_data:
            key = entry['key']
            if len(key) == 1 and key.isprintable() and not key.isspace():
                key_counts[key] = key_counts.get(key, 0) + 1
        
        most_common_keys = sorted(key_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        
        # Generate report string
        report = f"======= Typing Report =======\n"
        report += f"Total keys pressed: {total_keys}\n"
        report += f"Total words typed: {total_words}\n"
        report += f"Total typing time: {total_time:.2f} seconds\n"
        report += f"Average typing speed: {wpm:.1f} WPM\n"
        report += f"Average time between keys: {avg_time_between_keys:.3f} seconds\n"
        if most_common_keys:
            report += "Most common keys: " + ", ".join([f"'{k}' ({v} times)" for k, v in most_common_keys]) + "\n"
        report += "==========================\n"
        
        return report
    
    def clear_data(self):
        """Clear all collected typing data"""
        self.typing_data = []
        self.words = []
        self.last_key_time = None
        self.current_word = ""