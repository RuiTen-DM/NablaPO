"""Live state of robot.py in the terminal: who controls the robot, the mode, the remote, and what can be pressed now.
Standard library only; run.sh starts it on the robot's development computer (the text is Chinese for its operators).

    python3 status.py /dev/shm/r1_dance/status.json r1_dance      # status file, container

Keys: space = damping and end the program (a second emergency stop), j = joint table, q = leave (the program goes on).
"""

import json
import select
import shutil
import subprocess
import sys
import termios
import time
import tty
import unicodedata

RED, GREEN, YELLOW, BLUE, BOLD, DIM, OFF = ("\033[" + x + "m" for x in ("97;41", "30;42", "30;43", "97;44", "1", "2", "0"))
OWNER = {"unitree": (BLUE, "宇树自带运控"), "ours": (GREEN, "我们的运控"), "switching": (YELLOW, "正在切换，不要按键"),
         "none": (RED, "没有运控"), "unknown": (YELLOW, "正在查询")}
FSM = {0: "零力矩", 1: "阻尼", 4: "站立", 701: "躺倒起身", 702: "站立躺下", 811: "走路"}
KEYS = {"up": "上", "down": "下", "left": "左", "right": "右", "select": "Select", "start": "Start"}
ROWS = (("hip_pitch", "髋前后"), ("hip_roll", "髋左右"), ("hip_yaw", "髋旋转"), ("knee", "膝"), ("ankle_pitch", "踝俯仰"),
        ("ankle_roll", "踝侧翻"), ("shoulder_pitch", "肩前后"), ("shoulder_roll", "肩左右"), ("shoulder_yaw", "肩旋转"),
        ("elbow", "肘"), ("wrist_roll", "腕"))
FAULT = (("just taken over", "刚接管"), ("remote", "遥控器阻尼键"), ("program ends", "程序正在结束"),
         ("no LowState", "收不到机器人状态"), ("another program", "有别的程序在控制电机"), ("the control loop", "程序卡顿"),
         ("tilt", "倾斜过大"), ("joint speed", "关节速度过高"), ("bad sensor", "传感器数据异常"))
STALE = 1.0  # s


def width(s):
    n, skip = 0, False
    for c in s:
        skip = skip or c == "\033"
        if not skip:
            n += 2 if unicodedata.east_asian_width(c) in "WF" else 1
        elif c == "m":
            skip = False
    return n


def pad(s, n):
    return s + " " * max(0, n - width(s))


def name(joint):
    side, _, rest = joint.partition("_")
    if side == "waist":
        return {"roll": "腰侧倾", "yaw": "腰旋转"}[rest]
    return {"left": "左", "right": "右"}[side] + dict(ROWS)[rest]


def combo(keys):
    return " + ".join(KEYS.get(k, k) for k in keys)


def mode(s):
    if s["owner"] != "ours":
        f = s["fsm"]
        return "-" if f is None or s["owner"] != "unitree" else f"{FSM.get(f, '')}（FSM {f}）"
    if s["mode"] == "damp":
        return "阻尼（" + next((c for e, c in FAULT if s["fault"].startswith(e)), s["fault"]) + "）"
    if s["mode"] == "stand":
        return "站姿，已站好" if s["ready"] else f"正在站起 {100 * s['progress']:.0f} %"
    if s["mode"] == "dance":
        return f"跳舞 {s['dance']}，{s['time']:.0f} / {s['length']:.0f} 秒"
    v = s["cmd"]
    return "走路模式，站定" if not any(v) else f"走路：前 {v[0]:+.2f}  左 {v[1]:+.2f} m/s  左转 {v[2]:+.2f} rad/s"


def actions(s):
    """[(buttons, what they do now)], the most important first."""
    o, sw = s["owner"], f"按住 {combo(s['switch'])} 1 秒"
    stop = ("L2 + B", "阻尼")
    if s["fault"] == "program ends":
        return [("", "程序正在结束，不要按键")]
    if not s["enable"]:
        return [("", "只读：本程序不会接管。此时组合键由宇树运控响应，不要按组合键")]
    if not s["remote"]:
        return [("空格", "急停"), ("", "遥控器没有信号，按键无效：检查遥控器的开关、电量和距离")]
    if o == "unitree":
        if not s["estop_seen"]:
            return [("L2 + B", "先按一次，确认阻尼键有效；之后才允许接管")]
        if s["fsm"] in (0, 1):
            return [(sw, "接管（机器人必须吊起或躺倒）"), ("", "其他组合键现在由宇树运控响应，不要按 L2 + 上")]
        return [("L2 + B", f"宇树运控处于 FSM {s['fsm']}，可能正撑着机器人：先吊稳，再进阻尼")]
    if o == "none":
        return [(sw, "由我们接管（机器人必须吊起或躺倒）"), ("", "或在终端运行 ./run.sh stop 和 ./run.sh restore，恢复宇树运控")]
    if o != "ours":
        return [("", "请等待，不要按键")]
    if s["mode"] == "damp":
        return [("L2 + 上", "站起（机器人吊着）"), (sw, "交还给宇树运控（交还后是零力矩，必须吊着）")]
    if s["mode"] == "stand":
        return [stop] + ([("R2 + A", "进入走路模式（脚要着地）")] if s["ready"] else [])
    if s["mode"] == "dance":
        return [stop, ("R2 + A", "停舞，站住")]
    return [stop, ("摇杆", "左：前后左右；右：转向")] + \
           [(f"R2 + {KEYS.get(k, k)}", f"跳舞 {d}（先站定）") for k, d in zip(s["dance_keys"], s["dances"])]


def joints(s):
    d = dict(zip(s["joints"], zip(s["q"], s["err"], s["tau"], s["temp"])))
    active = s["owner"] == "ours" and s["mode"] != "damp"

    def cell(j):
        q, e, t, c = d[j]
        x = f"{q:+6.0f} {f'{e:+5.0f}' if active else '    -'} {t:+6.1f} {c:4.0f}"
        return f"{YELLOW}{x}{OFF}" if active and abs(e) > 10 or c > 70 else x
    head = "  角度  误差   力矩 温度"
    out = [DIM + pad("", 10) + pad("左" + head, 30) + "右" + head + "   （度，Nm，°C；误差 = 指令 - 实际）" + OFF]
    for k, n in ROWS:
        out.append(pad(" " + n, 10) + pad(cell("left_" + k), 30) + cell("right_" + k))
    out.append(pad(" 腰", 10) + pad(cell("waist_roll") + " 侧倾", 30) + cell("waist_yaw") + " 旋转")
    return out


def render(s, now, rows, table=None):
    """The screen as lines. table: show the joints (None: if there is room)."""
    age = now - s["time_now"]
    line = DIM + "─" * 76 + OFF
    out = [BOLD + " R1 运控状态" + OFF + f"   {time.strftime('%H:%M:%S', time.localtime(now))}"
           + ("" if s["enable"] else f"   {BLUE} 只读 {OFF}"), line]
    if age > STALE:
        out.append(f"{RED} 程序已 {age:.0f} 秒没有更新，下面是旧数据 {OFF}")
    color, who = OWNER[s["owner"]]
    out += [f" 控制权   {color} {who} {OFF}", f" 模式     {BOLD}{mode(s)}{OFF}"]
    if s["remote"]:
        r = f"{GREEN} 已连接 {OFF}  按下：{combo(s['keys']) or '无'}   摇杆：前 {s['sticks'][0]:+.1f} 右 {s['sticks'][1]:+.1f} 右转 {s['sticks'][2]:+.1f}"
    else:
        r = f"{RED} 没有信号：阻尼键无效，急停用空格键 {OFF}"
    lean = f"{'前' if s['lean'][0] >= 0 else '后'}倾 {abs(s['lean'][0]):.0f}°，{'左' if s['lean'][1] >= 0 else '右'}倾 {abs(s['lean'][1]):.0f}°"
    hot = max(range(len(s["temp"])), key=lambda i: s["temp"][i])
    soc = f"{s['soc']:.0f} %" if s["soc"] == s["soc"] else "未知"
    low = s["soc"] < s["min_soc"]
    bad = s["late"] > 5 or s["state_age"] > 0.05
    out += [" 遥控器   " + r, f" 电量     {RED if low else ''}{soc}{OFF}     最热电机 {s['temp'][hot]:.0f} °C（{name(s['joints'][hot])}）     机身 {lean}",
            f" 程序     {RED if bad else ''}每步 {1000 * s['calc']:.1f} ms，迟到 {s['late']:.0f}/50，状态延迟 {1000 * s['state_age']:.0f} ms{OFF}",
            line, BOLD + " 现在可以按" + OFF]
    out += [f"   {pad(BOLD + k + OFF, 24)}{what}" if k else f"   {what}" for k, what in actions(s)]
    foot = [line, f" {BOLD}空格{OFF} 急停：阻尼并结束程序    {BOLD}j{OFF} 关节表    {BOLD}q{OFF} 退出显示（程序继续运行）"]
    tab = [line] + joints(s)
    events = [line, BOLD + " 最近事件" + OFF] + ["   " + e[:110] for e in s["events"]]
    if table or (table is None and len(out) + len(tab) + 6 + len(foot) <= rows):
        out += tab
    room = rows - 1 - len(out) - len(foot)
    if room >= 3:
        out += events[:2] + events[2:][-(room - 2):]
    return out + foot


def running(container):
    r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", container], capture_output=True, text=True)
    return r.stdout.strip() == "true"


def main():
    path, container = sys.argv[1:3]
    fd, old = sys.stdin.fileno(), termios.tcgetattr(sys.stdin)
    table, checked, stopping, s = None, time.time(), False, None
    try:
        tty.setcbreak(fd)
        sys.stdout.write("\033[?1049h\033[?25l")
        while True:
            now = time.time()
            try:
                with open(path) as f:
                    s = json.load(f)
            except (OSError, ValueError):
                pass  # not there yet
            cols, rows = shutil.get_terminal_size()
            lines = render(s, now, rows, table) if s else [" 程序正在启动 ..."]
            if stopping:
                lines.insert(0, f"{RED} 已发出急停：阻尼 3 秒，然后恢复宇树运控 {OFF}" if s and s["enable"] else " 正在结束 ...")
            sys.stdout.write("\033[?7l\033[H" + "\n".join(x + "\033[K" for x in lines[:rows]) + "\033[J\033[?7h")
            sys.stdout.flush()
            if (s is None or now - s["time_now"] > STALE) and now - checked > 1:
                checked = now
                if not running(container):
                    return True
            if select.select([sys.stdin], [], [], 0.1)[0]:
                k = sys.stdin.read(1)
                if k == " " and not stopping:
                    stopping = True
                    subprocess.Popen(["docker", "kill", "--signal", "TERM", container], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
                elif k == "j":
                    table = not table
                elif k == "q":
                    return False
    except KeyboardInterrupt:
        return False
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        sys.stdout.write("\033[?25h\033[?1049l")
        sys.stdout.flush()


if __name__ == "__main__":
    if main():
        print("程序已结束。最后的输出：")
        subprocess.run(["docker", "logs", "--tail", "12", sys.argv[2]])
    else:
        print("程序仍在后台运行。./run.sh status 重新显示，./run.sh stop 结束。")
