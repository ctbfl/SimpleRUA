"""Scripted demonstrations. Only public robot calls are available."""


async def pick_place(call, update):
    """Known waypoints for the toy. Exercises the same API as the image agent."""
    update("I will pick up the cube and move it to the right.")
    await call("observe_goal")
    await call("gripper", width=.075)
    await call("move_xyzyaw", points=[[-.13, .04, .23, 0], [-.13, .04, .021, 0]])
    await call("gripper", width=.018)
    await call("move_xyzyaw", points=[[-.13, .04, .18, 0], [.13, .04, .18, 0], [.13, .04, .023, 0]])
    await call("gripper", width=.075)
    await call("move_l", points=[[.13, .04, .23, 0, 1, 0, 0]])
    await call("observe")
    update("The gripper is clear. The environment checks release and settling.")
