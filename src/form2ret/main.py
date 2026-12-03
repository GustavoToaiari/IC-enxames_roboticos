"""Navegação de 10 ePucks em agrupamento circular livre.

FORM_GROUP -> MOVE_GROUP -> MOVE_LINE/MOVE_RECT -> REFORM_GROUP -> MOVE_GROUP.
A passagem usa uma ou mais colunas conforme a largura livre, sem esperas
ou paradas para alinhar. Só reagrupa quando o último robô vê a passagem atrás.
O controle circular original permanece inalterado.
"""
import random
from itertools import combinations
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from Robot import Robot
import Parameters as P

NUM_ROBOTS = 10


def circular_passage_fit(robots, walls, origin, forward, exit_progress):
    """Verifica a faixa ocupada pelos robôs ainda não liberados da passagem.

    Projeta paredes e centros no eixo transversal congelado na detecção.
    A espessura das paredes usa a mesma aproximação por segmentos do projeto.
    Se as projeções das paredes se sobrepõem, não se afirma que o grupo cabe.
    """
    lateral = np.array([-forward[1], forward[0]])
    pending = [r for r in robots if float(np.dot(
        r.position - origin, forward)) < exit_progress]
    if not pending:
        return None
    coords = [float(np.dot(r.position - origin, lateral)) for r in pending]
    low, high = min(coords), max(coords)
    padding = (P.ROBOT_RADIUS + P.GROUP_PASSAGE_SIDE_CLEARANCE
               + P.GROUP_PASSAGE_EXPANSION_MARGIN)
    occupied = high - low + 2.0 * P.ROBOT_RADIUS
    required = high - low + 2.0 * padding
    intervals = []
    for wall in walls:
        ends = [float(np.dot(wall[k] - origin, lateral)) for k in ('a', 'b')]
        half = 0.5 * wall['thickness']
        intervals.append((min(ends) - half, max(ends) + half))
    intervals.sort(key=lambda x: (x[0] + x[1]) / 2.0)
    left, right = intervals[0][1], intervals[1][0]
    projected_width = right - left
    center_error = (low + high - left - right) / 2.0
    fits = (projected_width > 0.0
            and low - padding >= left - 1e-9
            and high + padding <= right + 1e-9)
    return dict(fits=fits, occupied=occupied, required=required,
                projected_width=projected_width, center_error=center_error)


def find_passage(leader, goal):
    """Prioriza a detecção já validada; amplia apenas o limite de largura.

    O alcance, o campo de visão e a geometria originais não mudam.
    """
    pair = leader.detect_passage_with_lanes(goal, return_pair=True)
    if pair is None:
        pair = leader.detect_passage_with_lanes(
            goal, return_pair=True, max_width=float('inf'))
    return pair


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
        # Cena com os dois muros informados; mantenha os nomes da sua cena.
        obstacle_paths = [
            *[sim.getObject(f'/Cuboid{i}') for i in range(1, 13)],
            sim.getObject('/Cylinder1')
        ]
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
        rect_last_log = None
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
        circular_monitor = False
        circular_last_log = None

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
            if new_state != state:
                print(f"[{now:.2f}s] {state} -> {new_state}")
            state = new_state
            state_since = now
            stable_since = None

        def stop_all():
            for robot in robots:
                robot.stop_robot()

        def next_goal(now):
            nonlocal goal_index, goal, leader, line_order
            nonlocal passage_armed, passage_clear_since, crossed_robots
            nonlocal rect_plan, circular_monitor, circular_last_log
            circular_monitor = False
            circular_last_log = None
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
                if find_passage(leader, goal) is None:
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

                # A detecção original tem prioridade. O filtro nominal não
                # substitui a avaliação da largura ocupada pelo grupo.
                # Se o círculo coube, continuar a verificar o mesmo par mesmo
                # quando os muros saírem do campo de visão dianteiro do líder.
                was_monitoring = circular_monitor
                if circular_monitor:
                    if all(float(np.dot(r.position - passage_origin,
                                        passage_forward)) >= passage_exit_progress
                           for r in robots):
                        circular_monitor = False
                        circular_last_log = None
                        passage_walls = None
                        print(f"[CIRCULAR {now:.1f}s] passagem liberada pelo grupo")
                    else:
                        passage_walls = passage_walls_fixed
                else:
                    passage_walls = (find_passage(leader, goal)
                                     if passage_armed else None)
                if passage_walls is not None and not was_monitoring:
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
                if passage_walls is not None:
                    fit = circular_passage_fit(
                        robots, passage_walls, passage_origin,
                        passage_forward, passage_exit_progress)
                    if fit is None:
                        circular_monitor = False
                        circular_last_log = None
                        passage_walls = None
                    else:
                        if (circular_last_log is None or not fit['fits']
                                or now - circular_last_log >= P.GROUP_PASSAGE_LOG_INTERVAL):
                            decision = ('MANTER CIRCULAR' if fit['fits']
                                        else 'RECONFIGURAR')
                            print(f"[DECISAO {now:.1f}s] abertura={free_width:.3f} m | "
                                  f"ocupada={fit['occupied']:.3f} m | "
                                  f"necessaria={fit['required']:.3f} m | "
                                  f"vao transversal={fit['projected_width']:.3f} m | "
                                  f"desalinhamento={abs(fit['center_error']):.3f} m | "
                                  f"{decision}")
                            circular_last_log = now
                        circular_monitor = fit['fits']
                        if circular_monitor:
                            # NÃO desarma: se o grupo expandir, reconfigura.
                            passage_walls = None
                        else:
                            circular_last_log = None

                if passage_walls is not None:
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
                        # Ordenar pela projeção no eixo da passagem, não
                        # pela distância euclidiana até o Goal.
                        ordered = sorted(robots, key=lambda r: float(np.dot(
                            r.position - passage_origin, passage_forward)),
                            reverse=True)
                        leader = ordered[0]
                        rect_lateral = lateral.copy()
                        rect_center_offset = sum(middle_offsets) / 2.0
                        offsets = [(lane - (lane_count - 1) / 2.0)
                                   * P.RECT_LANE_DISTANCE
                                   for lane in range(lane_count)]
                        rect_plan = {}
                        for row in range((len(ordered) + lane_count - 1) // lane_count):
                            members = ordered[row * lane_count:(row + 1) * lane_count]
                            # A ordem lateral é preservada dentro de cada linha.
                            members.sort(key=lambda r: float(np.dot(
                                r.position - passage_origin, rect_lateral)))
                            positions = [float(np.dot(r.position - passage_origin,
                                                       rect_lateral))
                                         for r in members]
                            # Se a última linha estiver incompleta, centralizar
                            # seus robôs; desempatar pelo menor deslocamento.
                            lanes = min(
                                combinations(range(lane_count), len(members)),
                                key=lambda ids: (
                                    round(sum(offsets[j] ** 2 for j in ids), 12),
                                    sum((pos - rect_center_offset - offsets[j]) ** 2
                                        for pos, j in zip(positions, ids))))
                            for robot, lane in zip(members, lanes):
                                rect_plan[robot] = {
                                    'row': row,
                                    'lane': lane,
                                    'offset': offsets[lane],
                                }
                        rect_last_log = None
                        print(f"[PASSAGEM] largura={free_width:.3f} m | "
                              f"colunas={lane_count}")
                        row_sizes = [sum(info['row'] == row for info in rect_plan.values())
                                     for row in range((len(robots) + lane_count - 1) // lane_count)]
                        print(f"[RETANGULO] robôs por linha: {row_sizes}")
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

                # Estrutura virtual móvel: todos compartilham a MESMA
                # referência longitudinal, estimada a partir do grupo real.
                # Não integra uma referência que poderia fugir dos robôs.
                progresses = {r: float(np.dot(r.position - passage_origin,
                                              passage_forward))
                              for r in rect_plan}
                reference = float(np.mean([
                    progresses[r] + info['row'] * P.RECT_ROW_DISTANCE
                    for r, info in rect_plan.items()
                ]))
                lateral_errors = []
                longitudinal_errors = []
                for robot, info in rect_plan.items():
                    reference_progress = reference - info['row'] * P.RECT_ROW_DISTANCE
                    point = (passage_origin
                             + reference_progress * passage_forward
                             + (rect_center_offset + info['offset']) * rect_lateral)
                    error = point - robot.position
                    lateral_errors.append(abs(float(np.dot(error, rect_lateral))))
                    longitudinal_errors.append(abs(float(np.dot(error, passage_forward))))
                    robot.run(robots, mode='rectangle', rectangle_target=point,
                              rectangle_forward=passage_forward)

                # Métricas apenas de diagnóstico: não atrasam a travessia.
                if rect_last_log is None or now - rect_last_log >= 2.0:
                    rect_last_log = now
                    print(f"[RETANGULO {now:.1f}s] "
                          f"erro lateral medio={100*np.mean(lateral_errors):.1f} cm | "
                          f"erro longitudinal medio={100*np.mean(longitudinal_errors):.1f} cm")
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
