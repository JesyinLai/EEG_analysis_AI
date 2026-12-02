from psychopy import visual, core, event, logging, sound
from pylsl import StreamInfo, StreamOutlet, local_clock, resolve_byprop
from random import random, shuffle
from datetime import datetime
from pathlib import Path
import os
import json
import winsound
import traceback
import faulthandler
import signal
import time
import glob

faulthandler.enable()

def signal_handler(sig, frame):
    print("FORCE QUIT VIA SIGINT")
    quit_safely()
signal.signal(signal.SIGINT, signal_handler)

BASE_DIR = Path(__file__).parent

# ----- LOAD CONFIG -----
if os.path.basename(os.getcwd()) == 'assessment_files':
    os.chdir('..')
config_path = os.path.join('config.json')
config = json.load(open(config_path, 'r'))

def parse_log_level(level):
    level_map = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL,
        'EXP': logging.EXP
    }
    return level_map.get(level, logging.NOTSET)

# ----- ASSESSMENT CONFIGURATION -----
SCREEN_NUMBER = config['Display']['ScreenNumber']
MONITOR_NAME = config['Display']['MonitorName']
EXPECTED_FRAME_RATE = config['Display']['MonitorFrameRate']
HEIGHT = config['Display']['MonitorHeight']
WIDTH = config['Display']['MonitorWidth']
RESPONSE_KEY = config['Stimulated']['ResponseKey']
DIM_PROB = config['Stimulated']['DimProb']
NUM_FLICKR_BLOCKS = config['Stimulated']['NumFlickrBlocks']
TEXT_HEIGHT_IN_DEG = config['Stimulated']['TextHeight']
LOG_DIR = config['Logging']['LogDir']
if LOG_DIR != 'default' and not os.path.exists(LOG_DIR):
    raise ValueError(f'Log directory from config.json does not exist: {LOG_DIR}')
LOG_STIM_EVENTS = config['Logging']['LogStimEvents']
LOG_LEVEL = parse_log_level(config['Logging']['LogLevel'])
GENERATE_CSV_LOG = config['Logging']['GenerateCSVLog']

gray_color = (127, 127, 127)
black_color = (0, 0, 0)
white_color = (255, 255, 255)

# Progress and transition constants
FADE_DURATION = 0.5

# ----- SETUP LOGGING -----
logging.console.setLevel(LOG_LEVEL)
DEFAULT_LOG_DIR = os.path.join('logs')
if LOG_DIR == 'default':
    LOG_DIR = DEFAULT_LOG_DIR
os.makedirs(LOG_DIR, exist_ok=True)

log_filename = datetime.now().strftime('STIMULATED_%Y-%m-%d_%H-%M-%S') + '.log'
log_path = os.path.join(LOG_DIR, log_filename)
log_file = logging.LogFile(log_path, level=LOG_LEVEL, filemode='w')

csv_filename = datetime.now().strftime('STIMULATED_%Y-%m-%d_%H-%M-%S') + '.csv'
csv_path = os.path.join(LOG_DIR, csv_filename)
csv_str = 'event_code,core_clock,local_clock,dt_clock\n'

def quit_safely():
    global csv_str
    try:
        if GENERATE_CSV_LOG and csv_str:
            with open(csv_path, 'w') as f:
                f.write(csv_str)
            logging.info("CSV log saved.")
    except Exception as e:
        print(f"CSV save failed: {e}")
    try:
        if 'win' in globals() and win:
            win.close()
    except:
        pass
    try:
        core.quit()
    except:
        import sys
        sys.exit(0)

# ----- SETUP STREAM -----
info = StreamInfo(name='CASBA JH-Flickr', type='Markers', channel_count=1,
                  channel_format='int32', source_id='PsychoPy')
outlet = StreamOutlet(info)

# ----- SETUP STIMULUS -----
win = visual.Window(
    size=(WIDTH, HEIGHT),
    units='deg',
    color=gray_color,
    colorSpace='rgb255',
    monitor=MONITOR_NAME,
    screen=SCREEN_NUMBER,
    fullscr=True,
    allowGUI=True,
    waitBlanking=True
)

# ==================== EEG RECORDING MONITOR ====================
eeg_status_text = visual.TextStim(
    win,
    text='EEG: SEARCHING...',
    font='Arial',
    height=0.8,  # Readable size
    color=(255, 255, 0),  # Yellow in rgb255
    pos=(-16, 6),  # Upper left, but safely inside screen
    anchorHoriz='left',
    colorSpace='rgb255',
    autoLog=False
)
print(f"EEG status text created at position {eeg_status_text.pos}")
print(f"Window size: {win.size}, units: {win.units}")

_last_path = None
_last_size = None  # Changed from 0 to None
_last_check = 0
_show_eeg_status = True  # Flag to control visibility

def check_eeg_recording():
    global _last_path, _last_size, _last_check
    now = time.time()
    if now - _last_check < 1.0:
        return
    _last_check = now

    # Correct pattern based on actual path structure
    pattern = r"C:\Program Files\Microsoft SQL Server\MSSQL*\MSSQL\DATA\*Catalog\*\*\*"
    
    print(f"Searching with pattern: {pattern}")
    files = glob.glob(pattern, recursive=False)
    
    if not files:
        eeg_status_text.text = "EEG: NOT FOUND"
        eeg_status_text.color = (255, 0, 0)  # Red
        print("EEG: NOT FOUND - no files match pattern")
        return

    # Get the most recently modified file
    latest = max(files, key=os.path.getmtime)
    
    print(f"Latest file: {latest}")
    # print(f"Last path was: {_last_path}")
    # print(f"Last size was: {_last_size}")
    
    if latest != _last_path:
        _last_path = latest
        _last_size = None  # Reset when we find a new file
        print(f"NEW EEG file detected - resetting baseline")

    try:
        size = os.path.getsize(latest)
        
        if _last_size is None:
            # First check - just record the size, don't make a judgment yet
            print(f"First check - recording baseline size: {size} bytes")
            _last_size = size
            eeg_status_text.text = "EEG: CHECKING..."
            eeg_status_text.color = (255, 255, 0)  # Yellow
            return  # Exit early so _last_size stays set
        
        size_change = size - _last_size
        print(f"File size: {size} bytes, change: {size_change} bytes since last check")
        
    except Exception as e:
        print(f"Error getting file size: {e}")
        eeg_status_text.text = "EEG: ERROR"
        eeg_status_text.color = (255, 0, 0)
        return

    # 100 KB/sec = ~100,000 bytes/sec, checking every 1 sec, so threshold should be ~50,000
    if size_change >= 50000:  # 50 KB threshold
        eeg_status_text.text = "EEG: RECORDING"
        eeg_status_text.color = (0, 255, 0)  # Lime green
        print(f"EEG: RECORDING (change: {size_change} bytes)")
    else:
        eeg_status_text.text = "EEG: NOT RECORDING"
        eeg_status_text.color = (255, 0, 0)  # Red
        print(f"EEG: NOT RECORDING (change: {size_change} bytes - threshold is 50000)")
    
    _last_size = size

def draw_eeg_status():
    """Helper to draw EEG status on top of everything"""
    global _show_eeg_status
    if _show_eeg_status:
        eeg_status_text.draw()
    # print(f"Drawing EEG status: {eeg_status_text.text}")  # Uncomment to debug

check_eeg_recording()
# =============================================================================

gabor = visual.GratingStim(
    win,
    tex='sin',
    mask='gauss',
    sf=0.8,
    name='gabor',
    size=(3, 3),
    pos=(0, 2.25),
    autoLog=False
)
fixation = visual.TextStim(
    win,
    text='+',
    font='Times New Roman',
    height=1.0,
    name='fixation',
    colorSpace='rgb255',
    color=(255,255,255),
    autoLog=False,
    autoDraw=True
)
bg_rect = visual.Rect(
    win,
    width=20,
    height=3,
    fillColor='black',
    lineColor='black',
    pos=(0, -12)
)
text_display = visual.TextStim(
    win,
    text='Please focus your eyes on the cross (+). Press ENTER, SPACE or LEFT CLICK the mouse when the cross flickers.',
    font='Arial',
    height=0.6,
    color=white_color,
    colorSpace='rgb255',
    wrapWidth=18,
    pos=(0, -12),
    autoLog=False
)

# ----- HELPER FUNCTIONS -----
def frames_to_secs(frames, frame_rate):
    return frames / frame_rate

def secs_to_frames(seconds, frame_rate):
    return seconds * frame_rate

def push_lsl_event(event_code):
    outlet.push_sample(x=[event_code])

def push_event_with_logging(event_code):
    if LOG_STIM_EVENTS:
        logging.log(level=logging.INFO, msg=f'{event_code}, {core.getAbsTime()}, {local_clock()}, {datetime.now()}')
    if GENERATE_CSV_LOG:
        global csv_str
        csv_str += f'{event_code},{core.getAbsTime()},{local_clock()},{datetime.now()}\n'
    push_lsl_event(event_code)

# ----- PRACTICE FUNCTION -----
def run_practice_session(response_keys=RESPONSE_KEY, frame_rate=EXPECTED_FRAME_RATE):
    if isinstance(response_keys, str) or response_keys is None:
        response_keys = [response_keys] if response_keys else []
    allowed_keys = ['escape'] + list(set(response_keys + ['return', 'space']))

    while True:
        if 'escape' in event.getKeys(keyList = ['escape']):
            quit_safely()

        fixation.autoDraw = False
        fixation.color = white_color
        win.color = gray_color
        win.flip(clearBuffer=True)

        panel = visual.Rect(win, width=20, height=10, fillColor=(50,50,50), lineColor=(220,220,220), lineWidth=2, colorSpace='rgb255', pos=(0,0), autoLog=False)
        msg = visual.TextStim(
            win,
            text=("We will start with a practice session.\n\n"
                  "Watch the cross (+) at the center of the screen.\n\n"
                  "When you see the cross flicker, please press ENTER, SPACE, or LEFT CLICK the mouse.\n\n"
                  "Try to respond as soon as possible.\n\n"
                  "Please ignore other items that appear on the screen.\n\n"
                  "Press ENTER or SPACE to begin the practice assessment."),
            font='Times New Roman', height=TEXT_HEIGHT_IN_DEG,
            colorSpace='rgb255', color=(255,255,255), autoLog=False
        )
        audio_file = BASE_DIR / "core" / "audio" / "C2-1.wav"
        winsound.PlaySound(str(audio_file), winsound.SND_FILENAME | winsound.SND_ASYNC)

        panel.draw()
        msg.draw()
        draw_eeg_status()
        win.flip()

        keys = event.waitKeys(keyList=['escape','return','space'])
        winsound.PlaySound(None, winsound.SND_PURGE)
        if keys and 'escape' in keys:
            win.color = gray_color
            win.flip()
            quit_safely()
            return
        event.clearEvents()

        # --- Practice run ---
        win.color = gray_color
        win.flip(clearBuffer=True)
        fixation.autoDraw = True

        flicker_duration = 0.2
        flicker_time = 3.0 ##Set the time for the flickering stimulus to occur
        response_window = 1.0
        ##practice_duration = 5.0
        ##flicker_start = 2.0
        ##flicker_frames = int(flicker_duration * frame_rate)
        ##flicker_remaining = flicker_frames
        ##flicker_iterations = 3 ##Set the number of flicker stimuli to experience
        ##response_made = False
        ##response_in_window = False
        ##mouse = event.Mouse(win=win)
        ##prev_mouse_down = False
        ##t0 = core.getTime()


        ##Trial 1
        response_time_1 = run_flickr_trial(10, False, frame_rate, dim_duration=0.2, response_keys=RESPONSE_KEY, practice_var = 1, flicker_time = flicker_time)
            
        ##Trial 2
        response_time_2 = run_flickr_trial(20, True, frame_rate, dim_duration=0.2, response_keys=RESPONSE_KEY, practice_var = 1, flicker_time = flicker_time)
            
        ##Trial 3
        response_time_3 = run_flickr_trial(30, False, frame_rate, dim_duration=0.2, response_keys=RESPONSE_KEY, practice_var = 1, flicker_time = flicker_time)

        # ##Response time for Trial 1 without flicker
        # if response_time_1 == None: ##If no response, then right
        #     rs_1 = "You responded correctly to the first stimulus by not pressing a button, since the central crosshair did not flicker."
        # else: ##If repsonse, then wrong
        #     rs_1 = "You responded to the first stimulus when the crosshair had not flickered. Please watch the central crosshair closely."

        ##Response time for Trial 2 with flicker
        if response_time_2 == None: ##No response, incorrect
            rs_2 = "Oops! You did not respond to the crosshair flicker. Please watch the crosshair and press ENTER when it flickers."
        elif len(response_time_2) > 1: ##Multiple responses during the second trial, incorrect
            rs_2 = "Oops! You pressed ENTER multiple times. Please only respond once per flicker."
        elif response_time_2[0] < flicker_time: ##Too early, incorrect
            rs_2 = "Oops! You pressed ENTER too early, please wait for the crosshair to flicker."
        elif flicker_time <= response_time_2[0] <= flicker_time + response_window: ##On time, correct
            rs_2 = "Perfect response!"
        elif response_time_2[0] > flicker_time + response_window: ##Late, incorrect
            rs_2 = "Oops! Your reaction was a bit too slow. Please press ENTER when the crosshair flickers."
        else:
            rs_2 = "Oops! Something unpredicted happened. Recommend trying again."

        ##Response time for Trial 3 without flicker
        # if response_time_3 == None: ##If no response, then right
        #     rs_3 = "You responded correctly to the third stimulus by not pressing a button, since the central crosshair did not flicker."
        # else: ##If repsonse, then wrong
        #     rs_3 = "You responded to the third stimulus when the crosshair had not flickered. Please watch the central crosshair closely."

        # while True:
        #     if 'escape' in event.getKeys(keyList = ['escape']):
        #         quit_safely()

        #     t = core.getTime() - t0
        #     check_eeg_recording()  # ← EEG check

        #     keys = event.getKeys(keyList = allowed_keys)
        #     buttons = mouse.getPressed()

        #     if 'escape' in keys:
        #         win.color = gray_color
        #         win.flip()
        #         quit_safely()
        #         return

        #     if flicker_start <= t and flicker_remaining > 0:
        #         if flicker_remaining == flicker_frames:
        #             fixation.color = (160, 160, 160)
        #         flicker_remaining -= 1
        #         if flicker_remaining == 0:
        #             fixation.color = white_color

        #     key_hit = any(k in keys for k in response_keys)
        #     mouse_hit = (buttons[0] and not prev_mouse_down)
        #     if (key_hit or mouse_hit) and not response_made:
        #         response_made = True
        #         if flicker_start <= t <= flicker_start + response_window:
        #             response_in_window = True
        #     prev_mouse_down = buttons[0]

        #     if 0.6 <= t < (practice_duration + 0.6):
        #         gabor.phase = 0.0 if int((t - 0.6) * 10) % 2 == 0 else 0.5
        #         gabor.draw()

        #     bg_rect.draw()
        #     text_display.draw()
        #     draw_eeg_status()
        #     win.flip()

        #     if t >= practice_duration:
        #         break
        #     core.wait(0.004)

        # --- Feedback ---
        win.color = gray_color
        win.flip(clearBuffer=True)
        fixation.autoDraw = False
        
        # if response_made and response_in_window:
        #     fb = "Great! That was the right timing."
        # elif response_made and not response_in_window:
        #     fb = "You responded, but try to respond more quickly after you notice the cross flickers. We recommend trying again."
        # else:
        #     fb = "No response detected. Please watch closely and respond when you notice the cross flickers. We recommend trying again."

        panel = visual.Rect(win, width=20, height=14, fillColor=(50,50,50), lineColor=(220,220,220), lineWidth=2, colorSpace='rgb255', pos=(0,0), autoLog=False)
        feedback = visual.TextStim(
            win,
            text=("Feedback: " + rs_2 + "\n\nYou may press 'r' to repeat the practice assessment if you would like more practice or instructions are unclear.\n\n"
                  "When you feel ready, and you don't need more practice, press ENTER or SPACE to continue.\n\n"
                  "You can quit at any time by pressing the Escape Key (ESC)."),
            font='Times New Roman', height=TEXT_HEIGHT_IN_DEG,
            colorSpace='rgb255', color=(255,255,255), wrapWidth=18, autoLog=False
        )
        audio_file = BASE_DIR / "core" / "audio" / "C-p2.wav"
        winsound.PlaySound(str(audio_file), winsound.SND_FILENAME | winsound.SND_ASYNC)

        panel.draw()
        feedback.draw()
        draw_eeg_status()
        win.flip()

        keys = event.waitKeys(keyList=['escape','return','space','r'])
        winsound.PlaySound(None, winsound.SND_PURGE)
        if keys:
            if 'return' in keys or 'space' in keys:
                event.clearEvents()
                break
            elif 'r' in keys:
                event.clearEvents()
                continue
            elif 'escape' in keys:
                win.color = gray_color
                win.flip()
                event.clearEvents()
                quit_safely()
                return
        event.clearEvents()
        continue

    fixation.autoDraw = True
    fixation.color = white_color
    win.color = gray_color
    win.flip()
    
    # Hide EEG status indicator after practice
    global _show_eeg_status
    _show_eeg_status = False
    print("Practice complete - EEG status indicator hidden")

# ------- STIMULATED FUNCTIONS -----------------------------------------
def run_flickr_trial(stim_code, do_dim, frame_rate, dim_duration=0.2, response_keys=RESPONSE_KEY, practice_var = 0, flicker_time = 3.2):
    if stim_code == 10:
        gabor.sf = 0.8
        gabor.contrast = 0.9
    elif stim_code == 20:
        gabor.sf = 0.8
        gabor.contrast = 0.30
    elif stim_code == 30:
        gabor.sf = 3.1
        gabor.contrast = 0.97
    else:
        raise ValueError(f'Invalid stim_code: {stim_code}')
    
    stim_onset_happened = False
    motion_onset_happened = False
    motion_offset_happened = False

    dim_frames_duration = int(dim_duration * frame_rate)
    dim_frames_remaining = dim_frames_duration + 1
    dim_start_time = None
    if do_dim:
        if practice_var == 1:
            dim_start_time = flicker_time
        else:
            dim_start_time = 3.2 + random()
    
    drift_degrees_per_second = 1300
    phase_change_per_frame = (drift_degrees_per_second / 360) / frame_rate

    prev = 0
    mouse = event.Mouse(win=win)
    prev_mouse_pressed = False
    r_var = [] ##Holds response times for practice trials
    f_var = 0 ##Indicator of flicker start
    
    for f in range(int(secs_to_frames(5, frame_rate))):
        t = frames_to_secs(f, frame_rate)
        check_eeg_recording()  # ← EEG check
        
        if not stim_onset_happened:
            win.callOnFlip(push_event_with_logging, int(stim_code / 10))
            stim_onset_happened = True
        
        # ----- HANDLE GABOR -----
        if 0.4 <= t < 0.6:
            if not motion_onset_happened:
                win.callOnFlip(push_event_with_logging, int(stim_code + 1))
                motion_onset_happened = True
            gabor.phase = (gabor.phase + phase_change_per_frame) % 1
        elif motion_onset_happened and not motion_offset_happened:
            win.callOnFlip(push_event_with_logging, int(stim_code + 2))
            motion_offset_happened = True
        
        if 1.4 <= t < 4.4:
            curr = (int(t * 10) % 2)
            if prev != curr:
                if curr == 0:
                    gabor.phase += 0.5
                    if f_var == 0:
                        f_var = 1
                        win.callOnFlip(push_event_with_logging, int(stim_code + 3))
                else:
                    gabor.phase -= 0.5
                    # win.callOnFlip(push_event_with_logging, int(stim_code + 3))
            prev = curr
        
        if t < 4.4:
            gabor.draw()
        
        # ----- HANDLE FIXATION -----
        if do_dim and t > dim_start_time and dim_frames_remaining > 0:
            if dim_frames_remaining == dim_frames_duration + 1:
                win.callOnFlip(push_event_with_logging, int(stim_code + 103))
                fixation.color = (160, 160, 160)
            dim_frames_remaining -= 1
            if dim_frames_remaining == 0:
                fixation.color = white_color

        # ------ HANDLE RESPONSE ------
        keys = event.getKeys()
        buttons = mouse.getPressed()
        
        key_hit = any(k in keys for k in response_keys)
        mouse_hit = buttons[0] and not prev_mouse_pressed
        
        if key_hit or mouse_hit:
            push_event_with_logging(200)
            r_var.append(t)
        
        prev_mouse_pressed = buttons[0]
        
        if 'escape' in keys:
            print("Escape key pressed, quitting safely...")
            quit_safely()
        
        fixation.draw()
        bg_rect.draw()
        text_display.draw()
        draw_eeg_status()
        win.flip()

    if practice_var == 1 and r_var:
        return r_var

def run_flickr_block(dim_prob=0.25):
    for i in range(10):
        order = [10, 20, 30]
        shuffle(order)
        for stim_code in order:
            do_dim = random() < dim_prob
            run_flickr_trial(stim_code, do_dim, EXPECTED_FRAME_RATE, dim_duration=0.2, response_keys=RESPONSE_KEY)

def show_instructions_await_enter(text, keys=['return','space'], fade_dur=FADE_DURATION, audio_file=None):
    fixation.autoDraw = False

    panel = visual.Rect(win, width=20, height=10, fillColor=(50,50,50), lineColor=(220,220,220), lineWidth=2, colorSpace='rgb255', pos=(0,0), autoLog=False)
    instructions = visual.TextStim(win, text=text, font='Times New Roman', height=TEXT_HEIGHT_IN_DEG, name='instructions', colorSpace='rgb255', color=white_color, wrapWidth=18, autoLog=False, autoDraw=False)
    fade_panel = visual.Rect(win, width=22, height=12, fillColor=gray_color, lineColor=gray_color, lineWidth=2, colorSpace='rgb255', pos=(0,0), autoLog=False)

    fade_frames = max(1, int(fade_dur * EXPECTED_FRAME_RATE))
    alpha_step = 1.0 / fade_frames

    for i in range(0, fade_frames):
        fade_panel.opacity -= alpha_step
        panel.draw()
        instructions.draw()
        fade_panel.draw()
        check_eeg_recording()  # ← EEG check
        draw_eeg_status()
        win.flip()
        core.wait(1/60)
    
    # Fade is complete - fade_panel should be fully transparent now
    fade_panel.opacity = 0

    if audio_file is not None:
        winsound.PlaySound(str(audio_file), winsound.SND_FILENAME | winsound.SND_ASYNC)
    else:
        print('No audio to play here. Users may read text.')

    event.clearEvents(eventType='keyboard')

    allowed = ['escape'] + keys
    
    # Active waiting loop instead of blocking waitKeys
    pressed_key = None
    while pressed_key is None:
        check_eeg_recording()  # Keep checking EEG status
        panel.draw()
        instructions.draw()
        draw_eeg_status()  # Draw EEG status on top
        win.flip()
        
        pressed = event.getKeys(keyList=allowed)
        if pressed:
            pressed_key = pressed[0]
            winsound.PlaySound(None, winsound.SND_PURGE)
            break
        
        core.wait(0.1)  # Check every 100ms

    if pressed_key == 'escape':
        quit_safely()
    else:
        for i in range(fade_frames, 0, -1):
            fade_panel.opacity += alpha_step
            panel.draw()
            instructions.draw()
            fade_panel.draw()
            check_eeg_recording()  # ← EEG check
            draw_eeg_status()
            win.flip()
            core.wait(1/60)

            if i == 1:
                panel.autoDraw = False
                instructions.autoDraw = False
                fade_panel.autoDraw = False
                win.flip()

        fixation.autoDraw = True

# ----- MAIN FLOW -----
instructions_text = "Welcome to CASBA Ceregram, Part Two of Three.\n\nPlease press ENTER or SPACE to begin.\n\nAbort at any time by pressing the Escape Key (ESC)."
audio_file = BASE_DIR / "core" / "audio" / "Cintro2.wav"
show_instructions_await_enter(instructions_text, audio_file=audio_file)

win.color = gray_color
win.flip()

run_practice_session(response_keys=RESPONSE_KEY, frame_rate=EXPECTED_FRAME_RATE)

instructions_text = "You completed the practice session and are ready.\n\nPlease focus your eyes on the cross (+) in the center of the screen.\n\nWhen you see it flicker, press ENTER, SPACE, or LEFT CLICK the mouse.\n\nPlease do not stress: mistakes will not impact the result.\n\nPress ENTER or SPACE to begin.\n\n"
audio_file = BASE_DIR / "core" / "audio" / "C2-2.wav"
show_instructions_await_enter(text=instructions_text, audio_file=audio_file)

win.color = gray_color
win.fullscr = True
win.flip()
event.Mouse(visible=False)

fixation.draw()
bg_rect.draw()
text_display.draw()
win.flip()
core.wait(4.0)

for i in range(NUM_FLICKR_BLOCKS):
    win.callOnFlip(push_event_with_logging, 80)
    run_flickr_block(dim_prob=DIM_PROB)
    win.callOnFlip(push_event_with_logging, 90)
    if i < NUM_FLICKR_BLOCKS - 1:
        audio_file = BASE_DIR / "core" / "audio" / "Cbreak.wav"
        show_instructions_await_enter(text="You may now take a short break if needed.\n\nPlease press ENTER or SPACE to continue.", audio_file=audio_file)
        core.wait(4.0)

audio_file = BASE_DIR / "core" / "audio" / "Cf2.wav"
show_instructions_await_enter(text="Part Two of Three is Complete.\n\nPress ENTER or SPACE to close this window and inform your technician.", audio_file=audio_file)

quit_safely()