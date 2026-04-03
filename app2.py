import os
import pandas as pd
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import DataFrameLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_core.tools import Tool
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent

# ===================== 🔒 核心配置：API Key 封装（仅在此处配置，前端完全不展示） =====================
import os
try:
    DASHSCOPE_API_KEY = st.secrets["DASHSCOPE_API_KEY"]
except Exception:
    # 兼容本地测试时的环境变量读取
    DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
# 大模型与向量模型配置
MODEL_NAME = "qwen-plus"
EMBEDDING_MODEL = "text-embedding-v2"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# ===================== 1. 页面基本设置 =====================
st.set_page_config(page_title="电商评价多智能体分析系统", page_icon="🛒", layout="wide")
st.title("🛒 跨境电商评价智能洞察系统")
st.markdown("上传您的评价数据 (CSV)，多智能体中枢将为您提供宏观数据统计、微观情感溯源、产品改进洞察全链路分析。")

# ===================== 2. 侧边栏：仅保留数据上传，移除密钥输入 =====================
with st.sidebar:
    st.header("📂 数据接入")
    uploaded_file = st.file_uploader("上传已清洗的评价数据 (CSV格式)", type=["csv"])
    st.markdown("---")
    st.caption("📌 数据要求：必须包含 `cleaned_text` 列（评价原文），可选包含 `cons` 列（预提取的缺点）")

# ===================== 3. 核心工具函数 =====================
# 3.1 初始化多智能体中枢（修复原代码密钥覆盖bug，优化缓存）
@st.cache_resource
def initialize_agents(dataframe):
    # 初始化大模型
    llm = ChatOpenAI(
        model=MODEL_NAME,
        openai_api_key=DASHSCOPE_API_KEY,
        base_url=BASE_URL,
        temperature=0.3
    )

    # 初始化 Pandas 数据分析智能体
    pandas_agent = create_pandas_dataframe_agent(
        llm=llm,
        df=dataframe,
        verbose=True,
        agent_type="openai-tools",
        allow_dangerous_code=True
    )

    def pandas_analysis_tool(query: str) -> str:
        response = pandas_agent.invoke({"input": query})
        return response['output']

    tool_pandas = Tool(
        name="Data_Statistics_Analysis",
        func=pandas_analysis_tool,
        description="当用户询问关于数据的比例、数量统计、最大最小值等【数据统计/宏观类问题】时，使用此工具。"
    )

    # 初始化 RAG 评价原文检索智能体
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v2",
        dashscope_api_key=DASHSCOPE_API_KEY
    )
    loader = DataFrameLoader(dataframe, page_content_column="cleaned_text")
    docs = loader.load()
    vector_store = FAISS.from_documents(docs, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    system_prompt = (
        "你是一个专业的电商评价分析专家。请基于以下检索到的真实买家评价，回答用户的问题。\n"
        "你需要对检索到的信息进行总结和提炼。如果没有相关信息，请直接回答不不知道，要自己编造，你的所有回答都要围绕用户上传的数据集展开。\n"
        "以下是检索到的参考评价：\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{input}")])
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    def rag_search_tool(query: str) -> str:
        response = rag_chain.invoke({"input": query})
        return response['answer']

    tool_rag = Tool(
        name="Review_Text_Search",
        func=rag_search_tool,
        description="当用户询问关于评价的具体内容、具体抱怨、顾客感受等【语义/主观类问题】时，使用此工具搜索原话上下文。"
    )

    # 组装主管智能体
    tools = [tool_rag, tool_pandas]
    supervisor_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是顶级的电商评价分析主管。你手头有两个强大的工具：一个负责精准查阅买家原话（Review_Text_Search），另一个负责宏观数据统计（Data_Statistics_Analysis）。请根据用户的问题，聪明地选择一个或组合使用这两个工具来给出最专业、清晰的解答。"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    supervisor_agent = create_tool_calling_agent(llm, tools, supervisor_prompt)
    supervisor_executor = AgentExecutor(agent=supervisor_agent, tools=tools, verbose=True)

    return supervisor_executor, llm

# 3.2 新增：产品改进洞察报告生成函数（完整实现截图中的核心逻辑）
def generate_improvement_report(df, llm):
    # 步骤1：提取负面反馈数据，兼容两种数据格式
    if 'cons' in df.columns:
        # 优先使用预提取的缺点列
        all_cons = df['cons'].astype(str).tolist()
        filtered_cons = [c for c in all_cons if c not in ["[]", "['']", "", "nan"]]
        if not filtered_cons:
            st.warning("cons列中未提取到有效负面反馈，将从评价原文中自动分析")
            negative_text = "\n".join(df['cleaned_text'].astype(str).tolist())
        else:
            negative_text = "\n".join(filtered_cons)
    elif 'cleaned_text' in df.columns:
        # 无cons列时，从评价原文提取
        st.info("未检测到cons列，将自动从评价原文中提取负面反馈进行分析")
        negative_text = "\n".join(df['cleaned_text'].astype(str).tolist())
    else:
        raise ValueError("数据中必须包含 cleaned_text 列（评价原文）")

    # 步骤2：构建商业分析Prompt（通用版，适配全品类电商产品）
    analysis_prompt = f"""
你是一位资深的跨境电商产品经理和数据分析师。
以下是我们收集到的产品所有买家负面反馈与评价缺点：
{negative_text}

请你深度分析这些负面反馈，输出一份精简专业的【产品改进洞察报告】。报告必须严格包含以下两个部分：
1. 【核心痛点 Top 3】：归纳消费者最抱怨的三个核心问题（如物流包装、产品口感、质量、价格、尺寸等），每个痛点需简述用户反馈的具体原因与占比特征。
2. 【改进建议】：针对上述三个核心痛点，给商家提出3条可落地、可量化的产品或运营优化建议，每条建议对应一个痛点。

报告格式使用Markdown，语言简洁专业，符合电商运营场景使用。
"""
    # 步骤3：调用大模型生成报告
    response = llm.invoke(analysis_prompt)
    return response.content

# ===================== 4. 主界面逻辑 =====================
# 前置校验：API Key是否已配置
if not DASHSCOPE_API_KEY or DASHSCOPE_API_KEY == "这里替换成你的阿里云DashScope API Key":
    st.error("❌ 请先在代码顶部配置你的阿里云DashScope API Key，配置完成后刷新页面即可使用")
    st.stop()

# 数据上传与加载
if uploaded_file:
    # 读取数据
    try:
        df = pd.read_csv(uploaded_file)
        # 校验必填列
        if 'cleaned_text' not in df.columns:
            st.error("❌ 上传的CSV文件中缺少必填列 `cleaned_text`，请检查数据格式")
            st.stop()
        st.success("✅ 数据加载成功！")
    except Exception as e:
        st.error(f"数据读取失败：{e}")
        st.stop()

    # 数据预览面板
    with st.expander("👀 点击预览数据前 5 行"):
        st.dataframe(df.head(), use_container_width=True)

    # 初始化智能体与大模型
    with st.spinner("正在构建向量数据库与多智能体中枢，请稍候..."):
        try:
            agent_executor, llm = initialize_agents(df)
            st.session_state['agent_ready'] = True
            st.session_state['df'] = df
            st.session_state['llm'] = llm
        except Exception as e:
            st.error(f"初始化失败，请检查 API Key 有效性：{e}")
            st.session_state['agent_ready'] = False
            st.stop()

    # ===================== 新增：产品改进洞察报告板块 =====================
    st.markdown("---")
    st.subheader("📊 产品改进洞察报告")
    st.markdown("一键深度分析全量负面反馈，输出核心痛点与可落地优化建议")

    # 报告生成按钮与状态管理
    col1, col2 = st.columns([2, 8])
    with col1:
        generate_btn = st.button("🚀 生成洞察报告", type="primary", use_container_width=True)
    with col2:
        clear_btn = st.button("清空报告", use_container_width=True)

    # 清空报告逻辑
    if clear_btn:
        if 'improvement_report' in st.session_state:
            del st.session_state['improvement_report']
        st.rerun()

    # 生成报告逻辑
    if generate_btn:
        with st.spinner("AI正在深度分析全量用户反馈，生成产品改进洞察报告..."):
            try:
                report = generate_improvement_report(st.session_state['df'], st.session_state['llm'])
                st.session_state['improvement_report'] = report
            except Exception as e:
                st.error(f"报告生成失败：{e}")

    # 报告展示与下载
    if 'improvement_report' in st.session_state:
        st.markdown(st.session_state['improvement_report'])
        # 报告下载按钮
        st.download_button(
            label="📥 下载报告 (Markdown格式)",
            data=st.session_state['improvement_report'],
            file_name="产品改进洞察报告.md",
            mime="text/markdown",
            use_container_width=True
        )

    # ===================== 对话聊天系统 =====================
    st.markdown("---")
    st.subheader("💬 智能对话分析")
    st.markdown("可以向AI主管提问，支持宏观数据统计、微观评价溯源、多维度交叉分析")

    # 聊天记录状态管理
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 渲染历史聊天记录
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 接收用户输入
    if st.session_state.get('agent_ready'):
        if prompt := st.chat_input("向 AI 主管提问（例如：统计差评比例，并告诉我他们抱怨最多的是什么？）"):
            # 保存用户问题
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # 调用智能体生成回复
            with st.chat_message("assistant"):
                with st.spinner("AI 主管正在调度工具分析中..."):
                    try:
                        response = agent_executor.invoke({"input": prompt})
                        answer = response['output']
                        st.markdown(answer)
                        # 保存助手回复
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                    except Exception as e:
                        st.error(f"分析过程中出现错误: {e}")

else:
    st.info("👈 请先在左侧上传包含 `cleaned_text` 列的 CSV 评价数据文件")
