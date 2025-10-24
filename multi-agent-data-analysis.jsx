import React, { useState } from 'react';
import { Upload, Database, BarChart3, Brain, Loader2, Download } from 'lucide-react';
import { BarChart, Bar, LineChart, Line, PieChart, Pie, Cell, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

export default function MultiAgentDataAnalysis() {
  const [file, setFile] = useState(null);
  const [data, setData] = useState(null);
  const [columns, setColumns] = useState([]);
  const [userQuery, setUserQuery] = useState('');
  const [messages, setMessages] = useState([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [currentAgent, setCurrentAgent] = useState('');
  const [chartData, setChartData] = useState(null);
  const [chartType, setChartType] = useState('bar');

  // Agent system prompts
  const agents = {
    coordinator: {
      name: 'Coordinator Agent',
      icon: Brain,
      prompt: `You are a Coordinator Agent in a multi-agent data analysis system. Your role is to:
1. Understand user requests about data analysis
2. Decide which agents to invoke (SQL Agent, Analysis Agent, or Visualization Agent)
3. Coordinate the workflow between agents

Respond ONLY with valid JSON in this format:
{
  "agents_to_call": ["sql", "analysis", "visualization"],
  "reasoning": "brief explanation",
  "user_message": "friendly message to user about what you'll do"
}

Available agents:
- "sql": For querying, filtering, aggregating data
- "analysis": For statistical analysis, insights, patterns
- "visualization": For creating charts and visual representations

DO NOT OUTPUT ANYTHING OTHER THAN VALID JSON.`
    },
    sql: {
      name: 'SQL Agent',
      icon: Database,
      prompt: `You are a SQL Agent that analyzes data. You receive data as JSON and user requests.

Your job is to:
1. Understand the data structure
2. Perform SQL-like operations (filter, aggregate, group, sort)
3. Return processed data

Respond ONLY with valid JSON in this format:
{
  "operation": "description of operation performed",
  "result": [...processed data array...],
  "insights": ["insight1", "insight2"]
}

DO NOT OUTPUT ANYTHING OTHER THAN VALID JSON.`
    },
    analysis: {
      name: 'Analysis Agent',
      icon: BarChart3,
      prompt: `You are an Analysis Agent that performs statistical analysis. You receive processed data and provide insights.

Your job is to:
1. Calculate statistics (mean, median, trends, correlations)
2. Identify patterns and anomalies
3. Provide actionable insights

Respond ONLY with valid JSON in this format:
{
  "statistics": {"stat_name": value},
  "insights": ["insight1", "insight2"],
  "recommendations": ["recommendation1", "recommendation2"]
}

DO NOT OUTPUT ANYTHING OTHER THAN VALID JSON.`
    },
    visualization: {
      name: 'Visualization Agent',
      icon: BarChart3,
      prompt: `You are a Visualization Agent that recommends and prepares data for charts.

Your job is to:
1. Analyze data structure and user intent
2. Recommend the best chart type (bar, line, pie)
3. Transform data into chart-ready format

Respond ONLY with valid JSON in this format:
{
  "chart_type": "bar|line|pie",
  "chart_data": [...array of objects with labels and values...],
  "x_axis": "field_name",
  "y_axis": "field_name",
  "title": "Chart title",
  "reasoning": "why this visualization"
}

DO NOT OUTPUT ANYTHING OTHER THAN VALID JSON.`
    }
  };

  const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899'];

  const handleFileUpload = async (event) => {
    const uploadedFile = event.target.files[0];
    if (!uploadedFile) return;

    setFile(uploadedFile);
    const text = await uploadedFile.text();
    const parsed = parseCSV(text);
    setData(parsed);
    setColumns(Object.keys(parsed[0] || {}));
    setMessages([{
      type: 'system',
      content: `Loaded ${parsed.length} rows with columns: ${Object.keys(parsed[0] || {}).join(', ')}`
    }]);
  };

  const parseCSV = (text) => {
    const lines = text.trim().split('\n');
    const headers = lines[0].split(',').map(h => h.trim());
    return lines.slice(1).map(line => {
      const values = line.split(',').map(v => v.trim());
      const obj = {};
      headers.forEach((header, i) => {
        const value = values[i];
        obj[header] = isNaN(value) ? value : Number(value);
      });
      return obj;
    });
  };

  const callAgent = async (agentType, context) => {
    setCurrentAgent(agents[agentType].name);
    
    const response = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: "claude-sonnet-4-20250514",
        max_tokens: 2000,
        messages: [
          { 
            role: "user", 
            content: `${agents[agentType].prompt}

Context:
${context}

Remember: Respond ONLY with valid JSON. No markdown, no backticks, no explanation outside JSON.`
          }
        ]
      })
    });

    const result = await response.json();
    let responseText = result.content[0].text;
    
    // Strip markdown code blocks
    responseText = responseText.replace(/```json\n?/g, "").replace(/```\n?/g, "").trim();
    
    return JSON.parse(responseText);
  };

  const processQuery = async () => {
    if (!data || !userQuery.trim()) return;

    setIsProcessing(true);
    setMessages(prev => [...prev, { type: 'user', content: userQuery }]);

    try {
      // Step 1: Coordinator decides workflow
      const coordinatorContext = `
User Query: ${userQuery}

Dataset Info:
- Rows: ${data.length}
- Columns: ${columns.join(', ')}
- Sample: ${JSON.stringify(data.slice(0, 2))}`;

      const coordination = await callAgent('coordinator', coordinatorContext);
      
      setMessages(prev => [...prev, {
        type: 'agent',
        agent: 'Coordinator',
        content: coordination.user_message
      }]);

      let processedData = data;
      let analysisResult = null;
      let vizResult = null;

      // Step 2: Execute agents as coordinated
      if (coordination.agents_to_call.includes('sql')) {
        const sqlContext = `
User Query: ${userQuery}
Data: ${JSON.stringify(data)}
Task: Process this data according to the user's request.`;

        const sqlResult = await callAgent('sql', sqlContext);
        processedData = sqlResult.result;
        
        setMessages(prev => [...prev, {
          type: 'agent',
          agent: 'SQL Agent',
          content: `${sqlResult.operation}\n\nInsights:\n${sqlResult.insights.map(i => `• ${i}`).join('\n')}`
        }]);
      }

      if (coordination.agents_to_call.includes('analysis')) {
        const analysisContext = `
User Query: ${userQuery}
Data: ${JSON.stringify(processedData.slice(0, 100))}
Task: Analyze this data and provide statistical insights.`;

        analysisResult = await callAgent('analysis', analysisContext);
        
        setMessages(prev => [...prev, {
          type: 'agent',
          agent: 'Analysis Agent',
          content: `Statistics:\n${Object.entries(analysisResult.statistics).map(([k, v]) => `• ${k}: ${v}`).join('\n')}\n\nInsights:\n${analysisResult.insights.map(i => `• ${i}`).join('\n')}\n\nRecommendations:\n${analysisResult.recommendations.map(r => `• ${r}`).join('\n')}`
        }]);
      }

      if (coordination.agents_to_call.includes('visualization')) {
        const vizContext = `
User Query: ${userQuery}
Data: ${JSON.stringify(processedData.slice(0, 50))}
Columns: ${columns.join(', ')}
Task: Recommend and prepare a visualization for this data.`;

        vizResult = await callAgent('visualization', vizContext);
        
        setChartType(vizResult.chart_type);
        setChartData(vizResult.chart_data);
        
        setMessages(prev => [...prev, {
          type: 'agent',
          agent: 'Visualization Agent',
          content: `Created ${vizResult.chart_type} chart: ${vizResult.title}\n\nReasoning: ${vizResult.reasoning}`
        }]);
      }

    } catch (error) {
      setMessages(prev => [...prev, {
        type: 'error',
        content: `Error: ${error.message}`
      }]);
    }

    setIsProcessing(false);
    setCurrentAgent('');
    setUserQuery('');
  };

  const renderChart = () => {
    if (!chartData) return null;

    const commonProps = {
      data: chartData,
      margin: { top: 20, right: 30, left: 20, bottom: 20 }
    };

    switch (chartType) {
      case 'bar':
        return (
          <ResponsiveContainer width="100%" height={400}>
            <BarChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <Tooltip />
              <Legend />
              <Bar dataKey="value" fill="#3b82f6" />
            </BarChart>
          </ResponsiveContainer>
        );
      case 'line':
        return (
          <ResponsiveContainer width="100%" height={400}>
            <LineChart {...commonProps}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="value" stroke="#3b82f6" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        );
      case 'pie':
        return (
          <ResponsiveContainer width="100%" height={400}>
            <PieChart>
              <Pie
                data={chartData}
                dataKey="value"
                nameKey="name"
                cx="50%"
                cy="50%"
                outerRadius={120}
                label
              >
                {chartData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                ))}
              </Pie>
              <Tooltip />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        );
      default:
        return null;
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-8">
      <div className="max-w-7xl mx-auto">
        <div className="bg-white rounded-lg shadow-xl p-8 mb-6">
          <h1 className="text-4xl font-bold text-gray-800 mb-2">Multi-Agent Data Analysis</h1>
          <p className="text-gray-600 mb-6">Upload your data and let AI agents analyze it using SQL, statistics, and visualizations</p>
          
          {/* File Upload */}
          <div className="mb-6">
            <label className="flex items-center justify-center w-full h-32 border-2 border-dashed border-gray-300 rounded-lg cursor-pointer hover:border-blue-500 transition-colors">
              <div className="text-center">
                <Upload className="mx-auto mb-2 text-gray-400" size={32} />
                <span className="text-sm text-gray-600">
                  {file ? file.name : 'Upload CSV file'}
                </span>
              </div>
              <input
                type="file"
                accept=".csv"
                onChange={handleFileUpload}
                className="hidden"
              />
            </label>
          </div>

          {/* Data Preview */}
          {data && (
            <div className="mb-6 p-4 bg-gray-50 rounded-lg">
              <h3 className="font-semibold text-gray-700 mb-2">Dataset Loaded</h3>
              <p className="text-sm text-gray-600">
                {data.length} rows × {columns.length} columns: {columns.join(', ')}
              </p>
            </div>
          )}

          {/* Query Input */}
          {data && (
            <div className="flex gap-2 mb-6">
              <input
                type="text"
                value={userQuery}
                onChange={(e) => setUserQuery(e.target.value)}
                onKeyPress={(e) => e.key === 'Enter' && processQuery()}
                placeholder="Ask anything about your data... (e.g., 'Show me the top 5 items by sales' or 'Create a trend analysis')"
                className="flex-1 px-4 py-3 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                disabled={isProcessing}
              />
              <button
                onClick={processQuery}
                disabled={isProcessing || !userQuery.trim()}
                className="px-6 py-3 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-gray-300 disabled:cursor-not-allowed flex items-center gap-2"
              >
                {isProcessing ? (
                  <>
                    <Loader2 className="animate-spin" size={20} />
                    Processing...
                  </>
                ) : (
                  'Analyze'
                )}
              </button>
            </div>
          )}

          {/* Current Agent Status */}
          {isProcessing && currentAgent && (
            <div className="mb-6 p-4 bg-blue-50 border border-blue-200 rounded-lg flex items-center gap-3">
              <Loader2 className="animate-spin text-blue-600" size={24} />
              <span className="text-blue-700 font-medium">{currentAgent} is working...</span>
            </div>
          )}
        </div>

        {/* Messages and Visualization */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Agent Messages */}
          <div className="bg-white rounded-lg shadow-xl p-6">
            <h2 className="text-2xl font-bold text-gray-800 mb-4">Agent Communications</h2>
            <div className="space-y-4 max-h-96 overflow-y-auto">
              {messages.map((msg, idx) => (
                <div
                  key={idx}
                  className={`p-4 rounded-lg ${
                    msg.type === 'user'
                      ? 'bg-blue-100 border-l-4 border-blue-500'
                      : msg.type === 'agent'
                      ? 'bg-green-50 border-l-4 border-green-500'
                      : msg.type === 'error'
                      ? 'bg-red-50 border-l-4 border-red-500'
                      : 'bg-gray-50 border-l-4 border-gray-400'
                  }`}
                >
                  {msg.agent && (
                    <div className="font-semibold text-sm text-gray-700 mb-1">
                      {msg.agent}
                    </div>
                  )}
                  <div className="text-sm text-gray-800 whitespace-pre-wrap">
                    {msg.content}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Visualization */}
          <div className="bg-white rounded-lg shadow-xl p-6">
            <h2 className="text-2xl font-bold text-gray-800 mb-4">Visualization</h2>
            {chartData ? (
              <div className="mt-4">
                {renderChart()}
              </div>
            ) : (
              <div className="h-96 flex items-center justify-center text-gray-400">
                <div className="text-center">
                  <BarChart3 size={64} className="mx-auto mb-4 opacity-50" />
                  <p>Visualizations will appear here</p>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Agent Info */}
        <div className="mt-6 bg-white rounded-lg shadow-xl p-6">
          <h3 className="text-xl font-bold text-gray-800 mb-4">Available Agents</h3>
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            {Object.entries(agents).map(([key, agent]) => (
              <div key={key} className="p-4 bg-gradient-to-br from-gray-50 to-gray-100 rounded-lg">
                <agent.icon className="mb-2 text-blue-600" size={24} />
                <h4 className="font-semibold text-gray-800">{agent.name}</h4>
                <p className="text-xs text-gray-600 mt-1">
                  {key === 'coordinator' && 'Orchestrates workflow'}
                  {key === 'sql' && 'Queries & filters data'}
                  {key === 'analysis' && 'Statistical insights'}
                  {key === 'visualization' && 'Creates charts'}
                </p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}