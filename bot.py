import asyncio
import logging
from aiogram import Bot, Dispatcher, html, F
from aiogram.filters import CommandStart, Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import Message, CallbackQuery, InlineKeyboardMarkup, InlineKeyboardButton

from config import BOT_TOKEN
from dataset import BUILDS_DATA
from recommender import BuildRecommender

logging.basicConfig(level=logging.INFO)

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
recommender = BuildRecommender()

# Состояния FSM для подбора сборки (основной флоу)
class RecommendationFlow(StatesGroup):
    selecting_game = State()
    selecting_goal = State()
    entering_inventory = State()

# Состояния FSM для простого просмотра сборок (команда /list)
class ViewBuildsFlow(StatesGroup):
    selecting_game = State()
    selecting_goal = State()

# Извлечение уникальных игр
GAMES = list(set(item["game"] for item in BUILDS_DATA))

def get_games_keyboard():
    buttons = [
        [InlineKeyboardButton(text=game, callback_data=f"game_{game}")]
        for game in GAMES
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)

def get_goals_keyboard(game: str):
    goals = list(set(item["goal"] for item in BUILDS_DATA if item["game"] == game))
    buttons = [
        [InlineKeyboardButton(text=goal, callback_data=f"goal_{goal}")]
        for goal in goals
    ]
    buttons.append([InlineKeyboardButton(text="⬅️ Назад", callback_data="back_to_games")])
    return InlineKeyboardMarkup(inline_keyboard=buttons)

# ==========================================
# ОБРАБОТЧИКИ ДЛЯ КОМАНДЫ /start (ПОДБОР)
# ==========================================

@dp.message(CommandStart())
async def command_start_handler(message: Message, state: FSMContext) -> None:
    await state.clear()
    await state.set_state(RecommendationFlow.selecting_game)
    await message.answer(
        f"Привет, {html.bold(message.from_user.full_name)}! 👋\n\n"
        f"Я бот-помощник, который подбирает игровые сборки на основе вашего инвентаря.\n"
        f"Для этого используются методы машинного обучения (TF-IDF векторизация и Cosine Similarity).\n\n"
        f"💡 Если у вас пока нет предметов, вы можете ознакомиться со списком всех сборок с помощью команды /list.\n\n"
        f"Выберите интересующую вас игру для начала подбора:",
        reply_markup=get_games_keyboard(),
        parse_mode="HTML"
    )

@dp.callback_query(RecommendationFlow.selecting_game, F.data.startswith("game_"))
async def game_selected(callback: CallbackQuery, state: FSMContext):
    game = callback.data.split("_")[1]
    await state.update_data(selected_game=game)
    await state.set_state(RecommendationFlow.selecting_goal)
    
    await callback.message.edit_text(
        text=f"Выбранная игра: {html.bold(game)}\n\nТеперь выберите цель вашей сборки:",
        reply_markup=get_goals_keyboard(game),
        parse_mode="HTML"
    )
    await callback.answer()

@dp.callback_query(RecommendationFlow.selecting_goal, F.data == "back_to_games")
async def back_to_games(callback: CallbackQuery, state: FSMContext):
    await state.set_state(RecommendationFlow.selecting_game)
    await callback.message.edit_text(
        text="Выберите интересующую вас игру для начала подбора:",
        reply_markup=get_games_keyboard()
    )
    await callback.answer()

@dp.callback_query(RecommendationFlow.selecting_goal, F.data.startswith("goal_"))
async def goal_selected(callback: CallbackQuery, state: FSMContext):
    goal = callback.data.replace("goal_", "")
    await state.update_data(selected_goal=goal)
    await state.set_state(RecommendationFlow.entering_inventory)
    
    user_data = await state.get_data()
    game = user_data.get("selected_game")
    
    await callback.message.edit_text(
        text=f"Игра: {html.bold(game)}\n"
             f"Цель: {html.bold(goal)}\n\n"
             f"Введите через запятую или пробел предметы, оружие или персонажей, "
             f"которые у вас уже есть.\n\n"
             f"Пример ввода: {html.italic('Kevlar, P250, Flashbang')}",
        parse_mode="HTML"
    )
    await callback.answer()

@dp.message(RecommendationFlow.entering_inventory)
async def process_inventory(message: Message, state: FSMContext):
    user_items = message.text
    user_data = await state.get_data()
    
    game = user_data.get("selected_game")
    goal = user_data.get("selected_goal")
    
    recommendations = recommender.recommend(game=game, goal=goal, user_items=user_items)
    
    if not recommendations:
        await message.answer(
            "Подходящие сборки не найдены. Попробуйте изменить параметры или перезапустите бота кнопкой /start."
        )
        await state.clear()
        return

    response_text = f"🤖 {html.bold('Анализ завершен. Рекомендованные сборки:')}\n\n"
    
    for i, rec in enumerate(recommendations, 1):
        match_pct = rec["match_score"] * 100
        response_text += (
            f"{i}. {html.bold(rec['build_name'])} (Совпадение: {match_pct:.1f}%)\n"
            f"🔹 Необходимые ресурсы: {html.code(rec['required_items'])}\n"
            f"📝 Описание: {rec['description']}\n\n"
        )
        
    response_text += "Чтобы начать сначала, используйте /start"
    
    await message.answer(response_text, parse_mode="HTML")
    await state.clear()


# ==========================================
# ОБРАБОТЧИКИ ДЛЯ КОМАНДЫ /list (ПРОСМОТР)
# ==========================================

@dp.message(Command("list"))
async def command_list_handler(message: Message, state: FSMContext) -> None:
    await state.clear()
    await state.set_state(ViewBuildsFlow.selecting_game)
    await message.answer(
        "📋 Режим просмотра доступных сборок.\n\n"
        "Выберите игру, для которой вы хотите посмотреть все варианты:",
        reply_markup=get_games_keyboard()
    )

@dp.callback_query(ViewBuildsFlow.selecting_game, F.data.startswith("game_"))
async def list_game_selected(callback: CallbackQuery, state: FSMContext):
    game = callback.data.split("_")[1]
    await state.update_data(selected_game=game)
    await state.set_state(ViewBuildsFlow.selecting_goal)
    
    await callback.message.edit_text(
        text=f"Игра: {html.bold(game)}\n\nВыберите ситуацию (цель) для просмотра сборок:",
        reply_markup=get_goals_keyboard(game),
        parse_mode="HTML"
    )
    await callback.answer()

@dp.callback_query(ViewBuildsFlow.selecting_goal, F.data == "back_to_games")
async def list_back_to_games(callback: CallbackQuery, state: FSMContext):
    await state.set_state(ViewBuildsFlow.selecting_game)
    await callback.message.edit_text(
        text="Выберите игру, для которой вы хотите посмотреть все варианты:",
        reply_markup=get_games_keyboard()
    )
    await callback.answer()

@dp.callback_query(ViewBuildsFlow.selecting_goal, F.data.startswith("goal_"))
async def list_goal_selected(callback: CallbackQuery, state: FSMContext):
    goal = callback.data.replace("goal_", "")
    user_data = await state.get_data()
    game = user_data.get("selected_game")
    
    # Фильтруем сборки из датасета по выбранной игре и ситуации
    builds = [
        b for b in BUILDS_DATA 
        if b["game"].lower() == game.lower() and b["goal"].lower() == goal.lower()
    ]
    
    if not builds:
        await callback.message.edit_text(
            text=f"Сборок для игры {html.bold(game)} с целью {html.bold(goal)} не найдено.\n\n"
                 f"Используйте /list или /start для перезапуска.",
            parse_mode="HTML"
        )
        await state.clear()
        await callback.answer()
        return
    
    response_text = f"📋 {html.bold('Список доступных сборок')} для {html.bold(game)} ({html.underline(goal)}):\n\n"
    
    for i, b in enumerate(builds, start=1):
        response_text += (
            f"{i}. {html.bold(b['build_name'])}\n"
            f"🔹 Требуемые предметы: {html.code(b['required_items'])}\n"
            f"📝 Описание: {b['description']}\n\n"
        )
        
    response_text += (
        "💡 Вы можете скопировать эти предметы и использовать их "
        "в команде /start для проверки процента совместимости!"
    )
    
    await callback.message.edit_text(text=response_text, parse_mode="HTML")
    await state.clear()
    await callback.answer()


# ==========================================
# ТОЧКА ВХОДА
# ==========================================

async def main():
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())