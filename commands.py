def handle_simple_command(text):
    text = text.lower()

    if "forward" in text:
        print("MOVE_FORWARD")

    elif "backward" in text:
        print("MOVE_BACKWARD")

    elif "left" in text:
        print("TURN_LEFT")

    elif "right" in text:
        print("TURN_RIGHT")

    elif "stop" in text:
        print("STOP")

    else:
        print("Unknown command")
