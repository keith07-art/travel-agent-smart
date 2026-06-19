# ==============================================
# 第一部分：纯Python导入
# ==============================================
import os
import datetime
import requests
from functools import lru_cache
import re
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing import Annotated, TypedDict
import concurrent.futures

# ==============================================
# 第二部分：全局配置
# ==============================================
API_KEY = os.getenv("GAODE_API_KEY", "")
MODEL_NAME = "qwen2:7b"
TEMPERATURE = 0.1
MAX_CONTEXT = 8192
DEBUG_MODE = True  # 开启调试模式，会显示详细的API调用信息
OLLAMA_BASE_URL = "https://economist-dairy-surgery.ngrok-free.dev"

# ==============================================
# 第三部分：天气API工具（增加调试和容错）
# ==============================================
def extract_pure_city_name(full_name: str) -> str:
    """
    提取纯城市名称，去掉省份、自治区等前缀
    例如："云南丽江" → "丽江"，"四川成都" → "成都"，"北京" → "北京"
    """
    # 常见省份和自治区前缀
    province_prefixes = [
        "云南", "四川", "贵州", "湖南", "湖北", "广东", "广西", "河南", "河北", "山东",
        "山西", "陕西", "甘肃", "青海", "江苏", "浙江", "安徽", "福建", "江西", "海南",
        "辽宁", "吉林", "黑龙江", "内蒙古", "新疆", "西藏", "宁夏", "北京", "上海",
        "天津", "重庆", "香港", "澳门"
    ]
    
    pure_name = full_name.strip()
    for prefix in province_prefixes:
        if pure_name.startswith(prefix):
            pure_name = pure_name[len(prefix):]
            break
    
    # 如果提取后为空，返回原名称
    return pure_name if pure_name else full_name

@lru_cache(maxsize=32)
def get_weather_forecast(city: str, date: str) -> dict:
    """获取指定城市指定日期的天气预报（带详细调试信息）"""
    BASE_URL = "https://restapi.amap.com/v3"
    
    try:
        # ✅ 第一步：提取纯城市名（核心修复点）
        pure_city = extract_pure_city_name(city)
        if DEBUG_MODE:
            print(f"[调试] 原始城市名：{city}，提取后：{pure_city}")
        
        date = str(date).strip()
        target_date = datetime.datetime.strptime(date, "%Y-%m-%d").date()
        today = datetime.date.today()
        max_forecast_date = today + datetime.timedelta(days=15)
        
        if DEBUG_MODE:
            print(f"[调试] 查询日期：{date}，今天：{today}，最远预报日期：{max_forecast_date}")
        
        if target_date < today:
            return {
                "date": date,
                "day_weather": "历史天气",
                "night_weather": "历史天气",
                "temp_low": 15,
                "temp_high": 25,
                "wind": "东北风",
                "power": "2",
                "advice": "携带薄外套，早晚温差较大"
            }
        
        if target_date > max_forecast_date:
            return {
                "date": date,
                "day_weather": "预报范围外",
                "night_weather": "预报范围外",
                "temp_low": 16,
                "temp_high": 24,
                "wind": "无",
                "power": "0",
                "advice": "携带雨具和防晒用品"
            }
        
        # ✅ 第二步：获取城市编码（增加错误处理和调试）
        location_url = f"{BASE_URL}/geocode/geo"
        location_params = {
            "address": pure_city,
            "key": API_KEY,
            "output": "json"
        }
        
        if DEBUG_MODE:
            print(f"[调试] 调用地理编码API：{location_url}?address={pure_city}&key=***")
        
        location_response = requests.get(location_url, params=location_params, timeout=10)
        location_data = location_response.json()
        
        if DEBUG_MODE:
            print(f"[调试] 地理编码API返回：{location_data}")
        
        # 检查API返回状态
        if location_data["status"] != "1":
            error_info = location_data.get("info", "未知错误")
            if DEBUG_MODE:
                print(f"[错误] 地理编码API失败：{error_info}")
            raise Exception(f"地理编码失败：{error_info}")
        
        if not location_data["geocodes"]:
            if DEBUG_MODE:
                print(f"[错误] 未找到城市：{pure_city}")
            raise Exception(f"未找到城市：{pure_city}")
        
        city_adcode = location_data["geocodes"][0]["adcode"]
        if DEBUG_MODE:
            print(f"[调试] 获取到城市编码：{city_adcode}")
        
        # ✅ 第三步：获取天气预报（增加错误处理和调试）
        weather_url = f"{BASE_URL}/weather/weatherInfo"
        weather_params = {
            "city": city_adcode,
            "key": API_KEY,
            "extensions": "all",
            "output": "json"
        }
        
        if DEBUG_MODE:
            print(f"[调试] 调用天气API：{weather_url}?city={city_adcode}&key=***")
        
        weather_response = requests.get(weather_url, params=weather_params, timeout=10)
        weather_data = weather_response.json()
        
        if DEBUG_MODE:
            print(f"[调试] 天气API返回状态：{weather_data['status']}，信息：{weather_data.get('info', '')}")
        
        if weather_data["status"] != "1":
            error_info = weather_data.get("info", "未知错误")
            if DEBUG_MODE:
                print(f"[错误] 天气API失败：{error_info}")
            raise Exception(f"天气查询失败：{error_info}")
        
        if not weather_data["forecasts"]:
            if DEBUG_MODE:
                print(f"[错误] 未获取到天气预报数据")
            raise Exception("未获取到天气预报数据")
        
        # ✅ 第四步：计算正确的日期索引
        day_index = (target_date - today).days
        if DEBUG_MODE:
            print(f"[调试] 日期索引：{day_index}")
        
        # 检查索引是否越界
        if day_index < 0 or day_index >= len(weather_data["forecasts"][0]["casts"]):
            if DEBUG_MODE:
                print(f"[错误] 日期索引越界：{day_index}，可用天数：{len(weather_data['forecasts'][0]['casts'])}")
            raise Exception(f"日期索引越界：{day_index}")
        
        daily_weather = weather_data["forecasts"][0]["casts"][day_index]
        if DEBUG_MODE:
            print(f"[调试] 获取到当日天气：{daily_weather}")
        
        # 生成出行建议
        day_weather = daily_weather["dayweather"]
        advice = "天气晴好，适合户外活动"
        if "雨" in day_weather or "雪" in day_weather:
            advice = "携带雨具，优先安排室内景点"
        elif int(daily_weather["daytemp"]) > 30:
            advice = "注意防暑防晒，避免中午户外活动"
        elif int(daily_weather["nighttemp"]) < 10:
            advice = "气温较低，携带厚外套"
        
        return {
            "date": date,
            "day_weather": daily_weather["dayweather"],
            "night_weather": daily_weather["nightweather"],
            "temp_low": int(daily_weather["nighttemp"]),
            "temp_high": int(daily_weather["daytemp"]),
            "wind": daily_weather["daywind"],
            "power": daily_weather["daypower"],
            "advice": advice
        }
    
    except Exception as e:
        error_msg = str(e)
        if DEBUG_MODE:
            print(f"[严重错误] 获取天气失败：{error_msg}")
        
        # 根据不同错误类型返回不同的提示
        if "INVALID_USER_KEY" in error_msg:
            return {
                "date": date,
                "day_weather": "API密钥无效",
                "night_weather": "请检查你的高德API密钥",
                "temp_low": 16,
                "temp_high": 24,
                "wind": "无",
                "power": "0",
                "advice": "API密钥无效，请检查并更新"
            }
        elif "DAILY_QUERY_OVER_LIMIT" in error_msg:
            return {
                "date": date,
                "day_weather": "今日配额已用完",
                "night_weather": "明日将自动恢复",
                "temp_low": 16,
                "temp_high": 24,
                "wind": "无",
                "power": "0",
                "advice": "今日API调用次数已达上限"
            }
        else:
            return {
                "date": date,
                "day_weather": f"获取失败",
                "night_weather": f"错误：{error_msg[:20]}",
                "temp_low": 16,
                "temp_high": 24,
                "wind": "无",
                "power": "0",
                "advice": "携带雨具和防晒用品"
            }

def get_all_weather_parallel(city: str, start_date: datetime.date, end_date: datetime.date) -> list:
    """并行获取所有日期的天气预报"""
    dates = []
    current_date = start_date
    while current_date <= end_date:
        dates.append(current_date.strftime("%Y-%m-%d"))
        current_date += datetime.timedelta(days=1)
    
    weather_list = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        future_to_date = {executor.submit(get_weather_forecast, city, date): date for date in dates}
        for future in concurrent.futures.as_completed(future_to_date):
            weather_list.append(future.result())
    
    weather_list.sort(key=lambda x: x["date"])
    return weather_list

# ==============================================
# 第四部分：LangGraph核心
# ==============================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

def agent_node(state: AgentState, llm):
    system_prompt = """
你是专业旅游规划师。
你必须严格按照下面提供的【输出模板】生成旅游行程，不得有任何偏差。
【输出模板】是强制性的，你不能修改、不能省略、不能添加任何不在模板中的内容。

# 输出模板（必须严格遵守）
## 你的专属旅游计划

### 第{{day_number}}天：{{day_theme}} | {{date}}
🌤️ 天气预报：
- 白天：{{day_weather}} | 夜间：{{night_weather}}
- 温度：{{temp_low}}℃ ~ {{temp_high}}℃
- 出行建议：{{advice}}

**上午**：
- 8:00-9:00 酒店早餐
- 9:00-12:00 {{morning_activity}}

**中午**：
- 12:00-13:30 {{lunch_activity}}

**下午**：
- 13:30-17:30 {{afternoon_activity}}

**晚上**：
- 17:30-19:00 {{dinner_activity}}
- 19:00-21:00 {{evening_activity}}

---

### 预算分配
- 交通费用：约{{transport_budget}}元
- 住宿费用：约{{accommodation_budget}}元
- 餐饮费用：约{{food_budget}}元
- 门票费用：约{{ticket_budget}}元
- 其他费用：约{{other_budget}}元
- 总预算：约{{total_budget}}元

### 温馨提示
1. {{tip1}}
2. {{tip2}}
3. {{tip3}}

# 严格规则
1. 行程天数必须与用户指定的天数完全一致，一天不多一天不少
2. 每天的天气预报部分必须完全按照模板格式填写，不能修改、不能省略
3. 天气预报的内容必须使用我提供给你的准确数据，不能自己编造
4. 行程内容要结合当天的天气情况和用户的兴趣偏好
5. 预算分配要合理，总和必须等于用户提供的总预算
6. 不要包含任何思考过程、解释说明或工具调用
7. 不要使用任何其他格式，严格按照上面的模板生成
"""

    messages = [{"role": "system", "content": system_prompt}] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

def should_continue(state: AgentState):
    return END

# ==============================================
# 第五部分：Streamlit界面
# ==============================================
def main():
    import streamlit as st
    
    st.set_page_config(
        page_title="旅游规划智能体",
        page_icon="🌍",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    try:
        test_resp = requests.get(OLLAMA_BASE_URL, timeout=10)
        if test_resp.status_code == 200:
            st.success("✅ 已成功连通后端Ollama大模型服务")
        else:
            st.error(f"⚠️ Ollama访问异常，响应码：{test_resp.status_code}")
    except Exception as e:
        st.error(f"❌ 无法连接Ollama隧道：{str(e)}")
        st.info("请检查本机是否开机、ngrok隧道是否在线")
        st.stop()

    @st.cache_resource(show_spinner="正在加载本地大模型...")
    def load_llm():
        return ChatOllama(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            base_url=OLLAMA_BASE_URL,
            num_ctx=MAX_CONTEXT,
            timeout=120, 
            num_thread=8,
            num_gpu=1,
            use_mlock=True
        )

    llm = load_llm()

    graph = StateGraph(AgentState)
    graph.add_node("agent", lambda state: agent_node(state, llm))
    graph.set_entry_point("agent")
    graph.add_edge("agent", END)
    agent = graph.compile()

    st.title("🌍 旅游规划智能体 v1.0")
    st.markdown("输入你的旅行需求，AI将为你生成包含**实时天气预报**的个性化详细行程")
    
    with st.sidebar:
        st.header("📝 填写旅行需求")
        
        destination = st.text_input("目的地", value="丽江", placeholder="例如：丽江")  # 默认改为纯城市名
        
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("开始日期", value=datetime.date.today() + datetime.timedelta(days=1))
        with col2:
            end_date = st.date_input("结束日期", value=datetime.date.today() + datetime.timedelta(days=3))
        
        col3, col4 = st.columns(2)
        with col3:
            people_count = st.number_input("人数", min_value=1, max_value=10, value=2)
        with col4:
            budget = st.number_input("总预算(元)", min_value=1000, value=5000, step=500)
        
        preferences = st.multiselect(
            "兴趣偏好",
            options=["自然风光", "美食探店", "历史文化", "亲子娱乐", "购物休闲"],
            default=["自然风光", "美食探店"]
        )
        
        generate_btn = st.button("✨ 生成专属行程", type="primary", use_container_width=True)
    
    result_container = st.container()
    
    if generate_btn:
        actual_days = (end_date - start_date).days + 1
        st.info(f"📅 已确认旅行时间：{start_date} 至 {end_date}，共 {actual_days} 天")
        
        with st.spinner("正在获取每日天气预报..."):
            weather_list = get_all_weather_parallel(destination, start_date, end_date)
        
        # ✅ 在界面上显示调试信息（可选）
        if DEBUG_MODE:
            with st.expander("🔧 天气API调试信息"):
                for weather in weather_list:
                    st.json(weather)
        
        # 构建天气信息字符串
        weather_info_str = ""
        for i, weather in enumerate(weather_list, 1):
            weather_info_str += f"""
第{i}天（{weather['date']}）天气预报：
- 白天：{weather['day_weather']}
- 夜间：{weather['night_weather']}
- 温度：{weather['temp_low']}℃ ~ {weather['temp_high']}℃
- 出行建议：{weather['advice']}
"""
        
        user_request = f"""
请为我生成一份{actual_days}天的{destination}旅游行程。
旅行时间：{start_date} 至 {end_date}
人数：{people_count}人
总预算：{budget}元
兴趣偏好：{', '.join(preferences)}

以下是每天的准确天气预报，你必须严格使用这些数据，不能自己编造：
{weather_info_str}

请严格按照我提供的输出模板生成行程。
"""
        
        with st.spinner("正在生成专属旅游计划..."):
            result = agent.invoke({
                "messages": [{"role": "user", "content": user_request}]
            })
            
            final_output = result["messages"][-1].content
            final_output = re.sub(r"```.*?```", "", final_output, flags=re.DOTALL)
            final_output = re.sub(r"\{.*?\}", "", final_output, flags=re.DOTALL)
            final_output = final_output.strip()
            
            with result_container:
                st.markdown(final_output)
                
                st.download_button(
                    label="📥 下载行程为文本文件",
                    data=final_output,
                    file_name=f"旅游计划_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )

if __name__ == "__main__":
    main()