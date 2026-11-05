"""Navegação de 10 ePucks em agrupamento circular livre.

FORM_GROUP -> MOVE_GROUP -> MOVE_LINE/MOVE_RECT -> REFORM_GROUP -> MOVE_GROUP.
A passagem usa uma ou mais colunas conforme a largura livre, sem esperas
ou paradas para alinhar. Só reagrupa quando o último robô vê a passagem atrás.
O controle circular original permanece inalterado.
"""
import random
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from Robot import Robot
import Parameters as P

NUM_ROBOTS = 10


def main():
    if P.RANDOM_SEED is not None:
        random.seed(P.RANDOM_SEED)

    client = RemoteAPIClient()
    sim = client.getObject('sim')
    client.setStepping(True)
    created_epucks = []
    robots = []

    try:
        goal_paths = [sim.getObject(f'/Goal{i}') for i in range(1, 5)]
        obstacle_paths = ([sim.getObject(f'/Cuboid{i}') for i in range(1, 13)]
                          + [sim.getObject('/Cylinder1')])
        obstacle_cache = Robot.create_obstacle_cache(sim, obstacle_paths)
        created_epucks = Robot.create_epucks(sim, NUM_ROBOTS, obstacle_cache)

        for i in range(1, NUM_ROBOTS + 1):
            robots.append(Robot(
                name=f'ePuck{i}',
                base=sim.getObject(f'/ePuck{i}/base'),
                goal_paths=goal_paths,
                wheel_path=(sim.getObject(f'/ePuck{i}/leftJoint'),
                            sim.getObject(f'/ePuck{i}/rightJoint')),
                obstacles=obstacle_cache, sim=sim
            ))

        if sim.getSimulationState() == sim.simulation_stopped:
            sim.startSimulation()

        for robot in robots:
            robot.get_pose_2d()

        goal_index = 0
        goal = robots[0].goal_positions[goal_index]
        leader = Robot.choose_leader(robots, goal)
        line_order = None
        # NOVO: metadados usados exclusivamente na passagem retangular.
        rect_plan = None
        rect_lateral = None
        rect_center_offset = None
        state = 'FORM_GROUP'
        state_since = sim.getSimulationTime()
        stable_since = None
        passage_armed = True
        passage_clear_since = None
        # Dados congelados na entrada da passagem. Não mudam a formação original.
        passage_origin = None
        passage_forward = None
        passage_exit_progress = None
        passage_exit_target = None
        passage_walls_fixed = None
        passage_lookback_radius = None
        crossed_robots = set()

        def last_robot_sees_passage_behind():
            """Último em avanço: já saiu e vê o par de paredes atrás de si."""
            last = min(robots, key=lambda r: float(np.dot(
                r.position - passage_origin, passage_forward)))
            last_progress = float(np.dot(
                last.position - passage_origin, passage_forward))
            return (last_progress >= passage_exit_progress
                    and last.passage_visible_behind(
                        passage_walls_fixed, passage_lookback_radius))

        def change_state(new_state, now):
            nonlocal state, state_since, stable_since
            state = new_state
            state_since = now
            stable_since = None

        def stop_all():
            for robot in robots:
                robot.stop_robot()

        def next_goal(now):
            nonlocal goal_index, goal, leader, line_order
            nonlocal passage_armed, passage_clear_since, crossed_robots
            nonlocal rect_plan
            stop_all()
            goal_index += 1
            if goal_index >= len(goal_paths):
                return False
            goal = robots[0].goal_positions[goal_index]
            Robot.clear_line_data(robots)
            line_order = None
            rect_plan = None
            crossed_robots.clear()
            leader = Robot.choose_leader(robots, goal)
            passage_armed = False
            passage_clear_since = None
            change_state('REFORM_GROUP', now)
            return True

        while True:
            client.step()
            now = sim.getSimulationTime()
            for robot in robots:
                robot.get_pose_2d()

            if not passage_armed and state in ('MOVE_GROUP', 'REFORM_GROUP'):
                # Rearmar ao deixar de enxergar a passagem, sem temporizador.
                if not leader.detect_passage_with_lanes(goal):
                    passage_armed = True
                    passage_clear_since = None

            if state in ('FORM_GROUP', 'REFORM_GROUP'):
                # Comandar líder PRIMEIRO: o limitador dos seguidores usa
                # a velocidade que ele realmente pediu neste ciclo.
                if state == 'FORM_GROUP':
                    leader.run(robots, mode='group_leader_form',
                               target_position=goal)
                else:
                    leader.run(robots, mode='group_leader_reform',
                               target_position=goal)

                for robot in robots:
                    if robot is not leader:
                        robot.run(robots, mode='group', leader=leader,
                                  target_position=goal,
                                  reforming=(state == 'REFORM_GROUP'))

                metrics = Robot.group_metrics(robots, leader, goal)
                if metrics['ready']:
                    if stable_since is None:
                        stable_since = now
                else:
                    stable_since = None

                stable_enough = (stable_since is not None and
                                 now - stable_since >= P.GROUP_STABLE_TIME)
                timed_out = now - state_since >= P.GROUP_FORM_TIMEOUT
                linked = (metrics['leader_nearest'] <=
                          P.LEADER_NEIGHBOR_SOFT_DISTANCE and
                          metrics['centroid_error'] <= P.GROUP_CENTER_TOL)
                if stable_enough or (timed_out and linked):
                    change_state('MOVE_GROUP', now)
                elif timed_out:
                    # Não libera um líder isolado apenas por timeout.
                    state_since = now
                continue

            if state == 'MOVE_GROUP':
                if leader.arrived_target(goal, stop=False):
                    if not next_goal(now):
                        break
                    continue

                # A detecção continua igual, mas agora também guarda o par de
                # paredes para identificar a saída de CADA agente.
                passage_walls = (leader.detect_passage_with_lanes(
                    goal, return_pair=True) if passage_armed else None)
                if passage_walls is not None:
                    passage_origin = leader.position.copy()
                    passage_forward = Robot.forward_direction(leader, goal)
                    lateral = np.array([-passage_forward[1], passage_forward[0]])

                    # A saída fica depois da extremidade mais à frente das
                    # paredes detectadas, com folga para o corpo do robô.
                    passage_exit_progress = max(
                        float(np.dot(endpoint - passage_origin, passage_forward))
                        + 0.5 * wall['thickness']
                        for wall in passage_walls
                        for endpoint in (wall['a'], wall['b'])
                    ) + P.ROBOT_RADIUS + P.PASSAGE_EXIT_MARGIN

                    # Referência fixa no centro da abertura. Um agente que
                    # ainda está na passagem não deve perseguir lateralmente
                    # o vizinho que já saiu e começou a se reagrupar.
                    middle_offsets = []
                    for wall in passage_walls:
                        _, closest = Robot.point_to_segment_distance(
                            passage_origin, wall['a'], wall['b'])
                        middle_offsets.append(float(np.dot(
                            closest - passage_origin, lateral)))
                    passage_exit_target = (
                        passage_origin
                        + (passage_exit_progress + P.LINE_DISTANCE) * passage_forward
                        + (sum(middle_offsets) / 2.0) * lateral
                    )

                    # Par de paredes mantido durante toda a travessia.
                    passage_walls_fixed = passage_walls
                    # Largura livre medida entre as superfícies das duas paredes.
                    wall_1, wall_2 = passage_walls
                    free_width = (Robot.segment_to_segment_distance(
                        wall_1['a'], wall_1['b'], wall_2['a'], wall_2['b'])
                        - 0.5 * (wall_1['thickness'] + wall_2['thickness']))
                    # O último deve enxergar as DUAS paredes olhando para trás,
                    # mesmo que a abertura comporte várias colunas.
                    passage_lookback_radius = max(
                        P.RECT_LEADER_VISION_RADIUS,
                        free_width + P.RECT_SIDE_CLEARANCE + P.PASSAGE_EXIT_MARGIN)
                    one_lane_width = (2 * P.ROBOT_RADIUS
                                      + 2 * P.RECT_SIDE_CLEARANCE)
                    lane_count = max(1, min(
                        len(robots), P.RECT_MAX_LANES,
                        1 + int(max(0.0, free_width - one_lane_width)
                                / P.RECT_LANE_DISTANCE)))

                    if lane_count >= 2:
                        # NOVO: retângulo com colunas paralelas, sem modificar
                        # a fila única nem o agrupamento circular existentes.
                        ordered = sorted(robots, key=lambda r: np.linalg.norm(
                            r.position - goal))
                        leader = ordered[0]
                        rect_lateral = lateral.copy()
                        rect_center_offset = sum(middle_offsets) / 2.0
                        offsets = [(lane - (lane_count - 1) / 2.0)
                                   * P.RECT_LANE_DISTANCE
                                   for lane in range(lane_count)]
                        rect_plan = {}
                        prev_in_lane = {}
                        for row in range((len(ordered) + lane_count - 1) // lane_count):
                            members = ordered[row * lane_count:(row + 1) * lane_count]
                            # Associação lateral pela proximidade, evitando
                            # cruzar robôs apenas para obter colunas exatas.
                            available = list(range(lane_count))
                            for robot in members:
                                lateral_pos = float(np.dot(
                                    robot.position - passage_origin, rect_lateral))
                                lane = min(available, key=lambda j: abs(
                                    lateral_pos - (rect_center_offset + offsets[j])))
                                available.remove(lane)
                                start_point = (passage_origin
                                               - row * P.RECT_ROW_DISTANCE * passage_forward
                                               + (rect_center_offset + offsets[lane])
                                               * rect_lateral)
                                rect_plan[robot] = {
                                    'row': row, 'lane': lane,
                                    'offset': offsets[lane],
                                    'front': prev_in_lane.get(lane),
                                    'start': start_point,
                                }
                                prev_in_lane[lane] = robot
                        crossed_robots.clear()
                        # Não interrompe o movimento para montar o retângulo.
                        passage_armed = False
                        passage_clear_since = None
                        change_state('MOVE_RECT', now)
                        continue

                    # ORIGINAL: uma única fila, sem pré-alinhamento.
                    leader, line_order = Robot.prepare_line_formation(robots, goal)
                    crossed_robots.clear()
                    # Sem parada de todos ou temporizador para iniciar a fila.
                    passage_armed = False
                    passage_clear_since = None
                    change_state('MOVE_LINE', now)
                    # Líder parte em t=0 sem pré-alinhamento. A espera
                    # sequencial não reduz a velocidade dele no corredor.
                    leader.run(robots, mode='go_to_goal', target_position=goal,
                               formation_context='line', passage_phase='crossing')
                    continue

                # Também no movimento, líder PRIMEIRO e seguidores depois.
                leader.run(robots, mode='group_leader_move', target_position=goal)
                for robot in robots:
                    if robot is not leader:
                        robot.run(robots, mode='group', leader=leader,
                                  target_position=goal, moving=True)
                continue

            if state == 'MOVE_RECT':
                # Saída determinada pelo ÚLTIMO robô fisicamente atrás.
                # Não há tempo de espera nem necessidade de estabilizar slots.
                if last_robot_sees_passage_behind():
                    rect_plan = None
                    crossed_robots.clear()
                    passage_armed = False
                    passage_clear_since = None
                    change_state('REFORM_GROUP', now)
                    continue

                # Todos seguem continuamente em colunas, inclusive os que
                # já saíram: não parar/reagrupar ninguém dentro da travessia.
                for robot, info in rect_plan.items():
                    progress = float(np.dot(
                        robot.position - passage_origin, passage_forward))
                    front_robot = info['front']
                    if front_robot is None:
                        reference_progress = progress + P.RECT_FORM_LOOKAHEAD
                    else:
                        front_progress = float(np.dot(
                            front_robot.position - passage_origin, passage_forward))
                        # A referência de avanço nunca fica atrás do robô,
                        # mesmo quando o da frente já saiu do corredor.
                        reference_progress = max(
                            front_progress - P.RECT_ROW_DISTANCE,
                            progress + P.RECT_FORM_LOOKAHEAD)
                    point = (passage_origin
                             + reference_progress * passage_forward
                             + (rect_center_offset + info['offset']) * rect_lateral)
                    robot.run(robots, mode='rectangle', rectangle_target=point,
                              rectangle_front=(front_robot is None))
                continue

            if state == 'MOVE_LINE':
                # A última posição longitudinal é a referência de conclusão.
                # A verificação geométrica de visão traseira é a mesma do retângulo.
                if last_robot_sees_passage_behind():
                    Robot.clear_line_data(robots)
                    line_order = None
                    crossed_robots.clear()
                    passage_armed = False
                    passage_clear_since = None
                    change_state('REFORM_GROUP', now)
                    continue

                # O líder continua avançando enquanto houver seguidores dentro.
                # Um Goal muito próximo da saída não o faz parar no corredor.
                leader_goal = goal
                if float(np.dot(goal - leader.position, passage_forward)) <= P.GOAL_TOL:
                    leader_goal = (leader.position
                                   + (P.GOAL_TOL + P.LINE_DISTANCE)
                                   * passage_forward)
                leader.run(robots, mode='go_to_goal', target_position=leader_goal,
                           formation_context='line', passage_phase='crossing')

                # Todos os seguidores se movimentam desde o início.
                # Se o vizinho da frente já saiu, mantém o alvo central original.
                for i, robot in enumerate(line_order):
                    if robot is leader:
                        continue
                    preceding = line_order[i - 1]
                    preceding_progress = float(np.dot(
                        preceding.position - passage_origin, passage_forward))
                    if preceding_progress >= passage_exit_progress:
                        # Mesmo depois que o vizinho sai, o alvo CENTRAL segue
                        # avançando; o ponto fixo antigo parava os seguidores.
                        progress = float(np.dot(
                            robot.position - passage_origin, passage_forward))
                        target_progress = max(
                            preceding_progress - P.LINE_DISTANCE,
                            progress + P.RECT_FORM_LOOKAHEAD)
                        moving_exit_target = (passage_exit_target
                                              + (target_progress
                                                 - passage_exit_progress
                                                 - P.LINE_DISTANCE)
                                              * passage_forward)
                        robot.run(robots, mode='line', static_line=False,
                                  line_exit_target=moving_exit_target)
                    else:
                        robot.run(robots, mode='line', static_line=False)
                continue

            raise RuntimeError(f'Estado inválido: {state}')

    except KeyboardInterrupt:
        pass
    finally:
        for robot in robots:
            try:
                robot.stop_robot()
            except Exception:
                pass
        try:
            if sim.getSimulationState() != sim.simulation_stopped:
                sim.stopSimulation()
        except Exception:
            pass
        for model in reversed(created_epucks):
            try:
                sim.removeModel(model)
            except Exception:
                pass


if __name__ == '__main__':
    main()
