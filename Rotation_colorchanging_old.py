from psychopy import visual, core, event, logging, sound
from pylsl import StreamInfo, StreamOutlet, local_clock, resolve_byprop

from random import shuffle
from datetime import datetime
from pathlib import Path

import os
import json
import numpy as np
import winsound
import traceback
import time
import glob

import faulthandler
faulthandler.enable()

import signal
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

RESPONSE_KEY = config['Rotation_colorchanging']['ResponseKey']
NUM_BLOCKS = config['Rotation_colorchanging']['NumBlocks']
TEXT_HEIGHT_IN_DEG = config['Rotation_colorchanging']['TextHeight']
if isinstance(RESPONSE_KEY, str):
    RESPONSE_KEY = [RESPONSE_KEY]
elif RESPONSE_KEY is None:
    RESPONSE_KEY = []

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
if LOG_DIR == DEFAULT_LOG_DIR and not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

log_filename = datetime.now().strftime('ROTATION_%Y-%m-%d_%H-%M-%S') + '.log'
log_path = os.path.join(LOG_DIR, log_filename)
log_file = logging.LogFile(log_path, level=LOG_LEVEL, filemode='w')

csv_filename = datetime.now().strftime('ROTATION_%Y-%m-%d_%H-%M-%S') + '.csv'
csv_path = os.path.join(LOG_DIR, csv_filename)
csv_str = 'event_code,core_clock,local_clock,dt_clock\n'

# ----- SAFE QUIT FUNCTION -----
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

def log_exception(where: str, exc: BaseException):
    logging.error(f"[EXCEPTION] {where}: {exc}\n{traceback.format_exc()}")

# ----- SETUP STREAM -----
info = StreamInfo(name='CASBA JH-Rotation', type='Markers', channel_count=1,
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
    height=0.8,
    color=(255, 255, 0),  # Yellow
    pos=(-16, 6),  # Upper left
    anchorHoriz='left',
    colorSpace='rgb255',
    autoLog=False
)
print(f"EEG status text created at position {eeg_status_text.pos}")

_last_path = None
_last_size = None
_last_check = 0
_show_eeg_status = True  # Flag to control visibility

def check_eeg_recording():
    global _last_path, _last_size, _last_check
    now = time.time()
    if now - _last_check < 1.0:
        return
    _last_check = now

    pattern = r"C:\Program Files\Microsoft SQL Server\MSSQL*\MSSQL\DATA\eego_001_StreamsCatalog\*\*\*"
    
    print(f"Searching with pattern: {pattern}")
    files = glob.glob(pattern, recursive=False)
    
    if not files:
        eeg_status_text.text = "EEG: NOT FOUND"
        eeg_status_text.color = (255, 0, 0)  # Red
        print("EEG: NOT FOUND - no files match pattern")
        return

    latest = max(files, key=os.path.getmtime)
    
    print(f"Latest file: {latest}")
    # print(f"Last path was: {_last_path}")
    # print(f"Last size was: {_last_size}")
    
    if latest != _last_path:
        _last_path = latest
        _last_size = None
        print(f"NEW EEG file detected - resetting baseline")

    try:
        size = os.path.getsize(latest)
        
        if _last_size is None:
            print(f"First check - recording baseline size: {size} bytes")
            _last_size = size
            eeg_status_text.text = "EEG: CHECKING..."
            eeg_status_text.color = (255, 255, 0)  # Yellow
            return
        
        size_change = size - _last_size
        print(f"File size: {size} bytes, change: {size_change} bytes since last check")
        
    except Exception as e:
        print(f"Error getting file size: {e}")
        eeg_status_text.text = "EEG: ERROR"
        eeg_status_text.color = (255, 0, 0)
        return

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
    global _show_eeg_status
    if _show_eeg_status:
        eeg_status_text.draw()

check_eeg_recording()
# =============================================================================

gabor = visual.GratingStim(
    win,
    tex='sin',
    mask='gauss',
    sf=0.8,
    contrast=0.3,
    name='gabor',
    size=(5, 2.5),
    pos=(0, 2.25),
    ori=0,
    autoLog=False,
)

fixation = visual.TextStim(
    win,
    text='+',
    font='Times New Roman',
    height=1.0,
    name='fixation',
    colorSpace='rgb255',
    color=white_color,
    autoLog=False,
    autoDraw=True
)

bg_rect = visual.Rect(
    win,
    width=20,
    height=3.0,
    fillColor='black',
    lineColor='black',
    pos=(0, -12)
)

text_display = visual.TextStim(
    win,
    text='Please focus on the cross (+). Press ENTER, SPACE or LEFT CLICK the mouse when you notice a color change in the moving item.',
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
    _orig_bg = win.color

    def set_bg_gray():
        win.color = gray_color
        win.flip(clearBuffer=True)

    if isinstance(response_keys, str) or response_keys is None:
        response_keys = [response_keys] if response_keys else []
    allowed_keys = ["escape"] + list(set(response_keys + ["return", "space"]))

    gabor.sf = 0.8
    gabor.contrast = 0.3
    gabor.size = (5, 2.5)
    gabor.ori = 0
    gabor.pos = (0, 2.25)
    gabor.phase = 0.0

    base_rgb = (130/255, 85/255, 85/255)
    changed_rgb = (220/255, 85/255, 85/255)

    while True:
        if 'escape' in event.getKeys(keyList = ['escape']):
            quit_safely()

        fixation.autoDraw = False
        set_bg_gray()
        
        panel = visual.Rect(win, width=20, height=10, fillColor=(50, 50, 50),
                          lineColor=(220, 220, 220), lineWidth=2,
                          colorSpace='rgb255', pos=(0, 0), autoLog=False)

        msg = visual.TextStim(
            win,
            text=("This will be a practice assessment with an example.\n\n"
            "Focus on the cross (+) at the center of the screen.\n\n"
            "A stimulus will periodically move across the screen and may change colors.\n\n"
            "If you notice the moving item change color, press ENTER, SPACE, or LEFT CLICK the mouse.\n\n"
            "Try to respond as soon as possible after you notice a color change.\n\n"
            "Press ENTER or SPACE to begin the practice assessment."),
            font='Times New Roman', height=TEXT_HEIGHT_IN_DEG,
            colorSpace='rgb255', color=white_color, autoLog=False
        )
        audio_file = BASE_DIR / "core" / "audio" / "C3-1.wav"
        winsound.PlaySound(str(audio_file), winsound.SND_FILENAME | winsound.SND_ASYNC)
        
        panel.draw()
        msg.draw()
        draw_eeg_status()
        win.flip()
        
        keys = event.waitKeys(keyList=["escape", "return", "space"])
        winsound.PlaySound(None, winsound.SND_PURGE)
        if keys and "escape" in keys:
            win.color = _orig_bg
            win.flip()
            quit_safely()
            return
        event.clearEvents()

        # Trial
        set_bg_gray()
        fixation.autoDraw = True

        t_total = 4.4
        static_dur = 0.4
        color_change_time = 2.4
        response_window = 1.0

        gabor.ori = 0
        gabor.pos = (0, 2.25)
        start_pos = gabor.pos
        end_pos = (0, -2.25)
        move_frames = int((t_total - static_dur) * frame_rate)
        dx = (end_pos[0] - start_pos[0]) / move_frames
        dy = (end_pos[1] - start_pos[1]) / move_frames

        gabor.setColor(base_rgb, 'rgb')
        response_made = False
        response_in_window = False

        mouse = event.Mouse(win=win)
        prev_mouse_down = False
        t0 = core.getTime()

        ##Practice Trial 1
        response_time_1 = run_rotation_trial(40, 330, frame_rate, response_keys=RESPONSE_KEY, practice_var = 1)

        ##Practice Trial 2
        response_time_2 = run_rotation_trial(70, 329, frame_rate, response_keys=RESPONSE_KEY, practice_var = 1)

        ##Practice Trial 3
        response_time_3 = run_rotation_trial(50, 303, frame_rate, response_keys=RESPONSE_KEY, practice_var = 1)

        ##Response time for Trial 1 without color change
        # if response_time_1 == None: ##If no response, then right
        #     rs_1 = "You responded correctly to the first stimulus by not pressing a button, since the color did not change."
        # else: ##If repsonse, then wrong
        #     rs_1 = "You responded to the first stimulus when the color had not changed. Please watch out for color change while fixating on the crosshair."

        ##Response time for Trial 2 with color change
        if response_time_2 == None: ##No response, incorrect
            rs_2 = "Oops! You didn't press ENTER when the color changed. But, it's ok if you didn't notice."
        elif len(response_time_2) > 1: ##Multiple responses during the second trial, incorrect
            rs_2 = "Oops! You responded multiple times. Please only respond once per change."
        elif response_time_2[0] < color_change_time: ##Too early, incorrect
            rs_2 = "Oops! You responded a bit too early. Please wait for the color to change."
        elif color_change_time <= response_time_2[0] <= color_change_time + response_window: ##On time, correct
            rs_2 = "Perfect response!"
        elif response_time_2[0] > color_change_time + response_window: ##Late, incorrect
            rs_2 = "Oops! Your reaction was a bit too slow. Please press ENTER when you see the color changed."
        else:
            rs_2 = "Oops! Something unpredicted happened during the second trial. Recommend trying again."

        ##Response time for Trial 3 with color change
        if response_time_3 == None: ##No response, incorrect
            rs_3 = "Oops! You didn't press ENTER when the color changed. But, it's OK! Not all color changes are obvious. You do NOT need to notice all of them."
        elif len(response_time_3) > 1: ##Multiple responses during the second trial, incorrect
            rs_3 = "Oops! You responded multiple times. Please only respond once per change."
        elif response_time_3[0] < color_change_time: ##Too early, incorrect
            rs_3 = "Oops! You responded a bit too early. Please wait for the color to change."
        elif color_change_time <= response_time_3[0] <= color_change_time + response_window: ##On time, correct
            rs_3 = "Perfect response!"
        elif response_time_3[0] > color_change_time + response_window: ##Late, incorrect
            rs_3 = "Oops! Your reaction was a bit too slow. Please press ENTER when you see the color changed."
        else:
            rs_3 = "Oops! Something unpredicted happened during the second trial. Recommend trying again."

        # while True:
        #     if 'escape' in event.getKeys(keyList = ['escape']):
        #         quit_safely()

        #     t = core.getTime() - t0
        #     check_eeg_recording()  # EEG check
            
        #     keys = event.getKeys(keyList=allowed_keys)
        #     buttons = mouse.getPressed()

        #     if 'escape' in keys:
        #         win.color = _orig_bg
        #         win.flip()
        #         quit_safely()
        #         return

        #     if t < static_dur:
        #         gabor.setColor(base_rgb, 'rgb')
        #     elif t < t_total:
        #         move_elapsed = int((t - static_dur) * frame_rate)
        #         move_elapsed = min(move_elapsed, move_frames)
        #         gabor.pos = (start_pos[0] + dx * move_elapsed,
        #                    start_pos[1] + dy * move_elapsed)

        #         if t >= color_change_time:
        #             gabor.setColor(changed_rgb, 'rgb')
        #         else:
        #             gabor.setColor(base_rgb, 'rgb')

        #     gabor.draw()
        #     bg_rect.draw()
        #     text_display.draw()
        #     draw_eeg_status()
        #     win.flip()

        #     key_hit = any(k in keys for k in response_keys)
        #     mouse_hit = (buttons[0] and not prev_mouse_down)

        #     if (key_hit or mouse_hit) and not response_made:
        #         response_made = True
        #         if t >= color_change_time and t <= color_change_time + response_window:
        #             response_in_window = True

        #     prev_mouse_down = buttons[0]

        #     if t >= t_total:
        #         break

        #     core.wait(0.004)

        # Feedback
        set_bg_gray()
        fixation.autoDraw = False

        # if response_made and response_in_window:
        #     fb = "Great! That was the right timing."
        # elif response_made and not response_in_window:
        #     fb = "You responded, but try to respond more quickly after you notice the color change."
        # else:
        #     fb = "No response detected. Watch closely and respond when you notice the color change."

        panel = visual.Rect(win, width=20, height=15, fillColor=(50, 50, 50),
                          lineColor=(220, 220, 220), lineWidth=2,
                          colorSpace='rgb255', pos=(0, 0), autoLog=False)
        
        feedback = visual.TextStim(
            win,
            text=("Feedback:\na) " + rs_2 + "\nb)" + rs_3 + "\n\nYou may press 'r' to repeat the practice assessment if you would like more practice or instructions are unclear.\n\n"
                  "When you feel you understand the task, press ENTER or SPACE to proceed with the assessment.\n\n"
                  "You can quit at any time by pressing the Escape Key (ESC)."),
            font='Times New Roman', height=TEXT_HEIGHT_IN_DEG,
            colorSpace='rgb255', color=white_color, wrapWidth=18, autoLog=False
        )
        audio_file = BASE_DIR / "core" / "audio" / "C-p2.wav"
        winsound.PlaySound(str(audio_file), winsound.SND_FILENAME | winsound.SND_ASYNC)
        
        panel.draw()
        feedback.draw()
        draw_eeg_status()
        win.flip()

        keys = event.waitKeys(keyList=['escape', 'return', 'space', 'r'])
        winsound.PlaySound(None, winsound.SND_PURGE)
        if keys:
            if 'return' in keys or 'space' in keys:
                event.clearEvents()
                break
            elif 'r' in keys:
                event.clearEvents()
                continue
            elif 'escape' in keys:
                win.color = _orig_bg
                win.flip()
                event.clearEvents()
                quit_safely()
                return

        event.clearEvents()
        continue

    panel.autoDraw = False
    feedback.autoDraw = False
    fixation.autoDraw = True
    fixation.color = white_color
    win.color = _orig_bg
    win.flip()
    
    # Hide EEG status after practice
    global _show_eeg_status
    _show_eeg_status = False
    print("Practice complete - EEG status indicator hidden")

# ------- Dictionary for color changing -----
color_dict = {}
base_color = {'r': 130, 'g': 85, 'b': 85}

for i in range(300, 330):
    j = i - 300
    if j < 15:
        step_r = -6
        color_dict[i] = {
            'BaseColor': base_color.copy(),
            'ColorStep': {'r': step_r * (j + 1), 'g': 0, 'b': 0}
        }
    elif j >= 15:
        step_r = 3
        step_g = -3
        color_dict[i] = {
            'BaseColor': base_color.copy(),
            'ColorStep': {'r': step_r * (j - 15 + 1), 'g': step_g * (j - 15 + 1), 'b': 0}
        }

color_dict[330] = {
    'BaseColor': base_color.copy(),
    'ColorStep': {'r': 0, 'g': 0, 'b': 0}
}

color_dict[331] = {
    'BaseColor': base_color.copy(),
    'ColorStep': {'r': 0, 'g': 0, 'b': 0}
}

# ------- ASSESSMENT FUNCTION --------------
def run_rotation_trial(stim_code, color_code, frame_rate, response_keys=RESPONSE_KEY, practice_var = 0):
    t_end = 4.4
    movement_duration = t_end - 0.4
    total_frames = int(secs_to_frames(movement_duration, frame_rate))
    r_var = [] ##Initializing response time list

    pos = 2.25
    if stim_code == 40:
        gabor.ori = 0
        gabor.pos = (0, pos)
        end_pos = (0, -pos)
    elif stim_code == 50:
        gabor.ori = 45
        gabor.pos = (pos, pos)
        end_pos = (-pos, -pos)
    elif stim_code == 60:
        gabor.ori = 90
        gabor.pos = (pos, 0)
        end_pos = (-pos, 0)
    elif stim_code == 70:
        gabor.ori = 135
        gabor.pos = (pos, -pos)
        end_pos = (-pos, pos)
    else:
        raise ValueError(f"Invalid stim_code: {stim_code}")

    movement_speed_x = (end_pos[0] - gabor.pos[0]) / total_frames
    movement_speed_y = (end_pos[1] - gabor.pos[1]) / total_frames

    has_stopped = False
    stim_onset_happened = False
    motion_onset_happened = False
    gabor_disappeared = False
    color_change_logged = False

    r1 = color_dict[color_code]['BaseColor']['r']
    g1 = color_dict[color_code]['BaseColor']['g']
    b1 = color_dict[color_code]['BaseColor']['b']
    r2 = r1 + color_dict[color_code]['ColorStep']['r']
    g2 = g1 + color_dict[color_code]['ColorStep']['g']
    b2 = b1 + color_dict[color_code]['ColorStep']['b']

    trial_start_time = core.getTime()
    mouse = event.Mouse(win=win)
    prev_mouse_pressed = False

    for f in range(int(secs_to_frames(t_end, frame_rate))):
        t = frames_to_secs(f, frame_rate)

        if not stim_onset_happened:
            win.callOnFlip(push_event_with_logging, int(stim_code))
            win.callOnFlip(push_event_with_logging, int(color_code))
            stim_onset_happened = True

        allowed_keys = ['escape'] + response_keys
        keys = event.getKeys(keyList=allowed_keys, timeStamped=True)
        buttons = mouse.getPressed()

        resp_hits = [(k, t) for (k, t) in keys if k in response_keys]
        esc_hits = [(k, t) for (k, t) in keys if k == "escape"]
        mouse_hit = buttons[0] and not prev_mouse_pressed

        if esc_hits:
            print("Escape key pressed, quitting safely...")
            quit_safely()
        elif resp_hits:
            key, t_abs = resp_hits[-1]
            rt = t_abs - trial_start_time
            push_event_with_logging(200)
            push_event_with_logging(int(rt * 1000))
            r_var.append(t)
        elif mouse_hit:
            t_abs = core.getTime()
            rt = t_abs - trial_start_time
            push_event_with_logging(200)
            push_event_with_logging(int(rt * 1000))
            r_var.append(t)

        prev_mouse_pressed = buttons[0]

        if 0 <= t < 0.4:
            color = (r1/255, g1/255, b1/255)
            gabor.setColor(color, 'rgb')
            gabor.draw()

        elif 0.4 <= t < t_end:
            if not motion_onset_happened:
                win.callOnFlip(push_event_with_logging, int(stim_code + 1))
                motion_onset_happened = True

            new_pos_x = gabor.pos[0] + movement_speed_x
            new_pos_y = gabor.pos[1] + movement_speed_y

            if abs(new_pos_x - end_pos[0]) < 0.01 and abs(new_pos_y - end_pos[1]) < 0.01:
                gabor.pos = end_pos
                has_stopped = True
                win.callOnFlip(push_event_with_logging, int(stim_code + 2))
            else:
                gabor.pos = (new_pos_x, new_pos_y)

            if t >= 2.4:
                color = (r2/255, g2/255, b2/255)
                if not color_change_logged:
                    win.callOnFlip(push_event_with_logging, 100)
                    win.callOnFlip(push_event_with_logging, int((core.getTime() - trial_start_time) * 1000))
                    color_change_logged = True
                gabor.setColor(color, 'rgb')

            gabor.draw()

        if not gabor_disappeared and t < t_end:
            gabor.draw()

        if has_stopped and t >= t_end:
            gabor.pos = end_pos
            gabor_disappeared = True

        fixation.draw()
        bg_rect.draw()
        text_display.draw()
        win.flip()

    # ITI
    iti_duration = np.random.uniform(1.5, 2.5)
    iti_frames = int(secs_to_frames(iti_duration, frame_rate))

    for _ in range(iti_frames):
        fixation.draw()
        bg_rect.draw()
        text_display.draw()
        win.flip()

    if practice_var == 1 and r_var:
        return r_var

def run_rotation_block():
    color_num = list(range(300, 332))
    shuffle(color_num)
    for rep in range(8):
        stim_code = [40, 50, 60, 70]
        shuffle(stim_code)
        for n in range(len(stim_code)):
            color_code = color_num[rep * 4 + n]
            if color_code < 300 or color_code > 332:
                raise ValueError(f"Invalid color_code: {color_code}")
            run_rotation_trial(stim_code[n], color_code, EXPECTED_FRAME_RATE, response_keys=RESPONSE_KEY)

def show_instructions_await_enter(text, keys=['return', 'space'], fade_dur=FADE_DURATION, audio_file=None):
    fixation.autoDraw = False

    panel = visual.Rect(win, width=20, height=10, fillColor=(50, 50, 50),
                       lineColor=(220, 220, 220), lineWidth=2,
                       colorSpace='rgb255', pos=(0, 0), autoLog=False)

    instructions = visual.TextStim(win, text=text, font='Times New Roman',
                                  height=TEXT_HEIGHT_IN_DEG, name='instructions',
                                  colorSpace='rgb255', color=white_color,
                                  wrapWidth=18, autoLog=False, autoDraw=False)

    fade_panel = visual.Rect(win, width=22, height=12, fillColor=gray_color,
                            lineColor=gray_color, lineWidth=2,
                            colorSpace='rgb255', pos=(0, 0), autoLog=False)

    fade_frames = max(1, int(fade_dur * EXPECTED_FRAME_RATE))
    alpha_step = 1 / fade_frames

    for i in range(0, fade_frames):
        fade_panel.opacity -= alpha_step
        panel.draw()
        instructions.draw()
        fade_panel.draw()
        check_eeg_recording()
        draw_eeg_status()
        win.flip()
        core.wait(1/60)

    fade_panel.opacity = 0

    if audio_file is not None:
        winsound.PlaySound(str(audio_file), winsound.SND_FILENAME | winsound.SND_ASYNC)
    else:
        print('No audio to play here. Users may read text.')

    event.clearEvents(eventType='keyboard')
    allowed = ["escape"] + keys

    pressed_key = None
    while pressed_key is None:
        check_eeg_recording()
        panel.draw()
        instructions.draw()
        draw_eeg_status()
        win.flip()

        pressed = event.getKeys(keyList=allowed)
        if pressed:
            pressed_key = pressed[0]
            winsound.PlaySound(None, winsound.SND_PURGE)
            break

        core.wait(0.1)

    if pressed_key == 'escape':
        quit_safely()
    else:
        for i in range(fade_frames, 0, -1):
            fade_panel.opacity += alpha_step
            panel.draw()
            instructions.draw()
            fade_panel.draw()
            check_eeg_recording()
            draw_eeg_status()
            win.flip()
            core.wait(1/60)

            if i == 1:
                panel.autoDraw = False
                instructions.autoDraw = False
                fade_panel.autoDraw = False
                win.flip()

        fixation.autoDraw = True

# --------------- ASSESSMENT ----------------------------------------------
instructions_text = "Welcome to CASBA Ceregram, Part Three of Three.\n\n" \
        "Please press ENTER or SPACE to begin.\n\n" \
        "Abort at any time by pressing the Escape Key (ESC)."

audio_file = BASE_DIR / "core" / "audio" / "Cintro3.wav"
show_instructions_await_enter(instructions_text, audio_file=audio_file)

win.color = gray_color
win.flip()

run_practice_session(response_keys=RESPONSE_KEY, frame_rate=EXPECTED_FRAME_RATE)

audio_file = BASE_DIR / "core" / "audio" / "C3-2.wav"
instructions_text = "You completed the practice session and are ready.\n\n" \
"Please focus your eyes on the cross (+) in the center of the screen.\n\n" \
"This time, you will see an object move across the screen, and it may change color.\n\n" \
"If you notice a color shift, please press ENTER, SPACE, or LEFT CLICK the mouse.\n\n" \
"Press ENTER or SPACE to begin the assessment.\n\n"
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

for i in range(NUM_BLOCKS):
    win.callOnFlip(push_event_with_logging, 80)
    run_rotation_block()
    win.callOnFlip(push_event_with_logging, 90)
    if i < NUM_BLOCKS - 1:
        audio_file = BASE_DIR / "core" / "audio" / "Cbreak.wav"
        show_instructions_await_enter(
            text="You may now take a short break if needed.\n\n" \
            "Please press ENTER or SPACE to continue.", audio_file=audio_file)
        core.wait(4.0)

audio_file = BASE_DIR / "core" / "audio" / "Cf3.wav"
show_instructions_await_enter(text="Part Three of Three is Complete.\n\nPress ENTER or SPACE to close this window and inform your technician.", audio_file=audio_file)

quit_safely()