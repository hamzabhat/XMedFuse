import React from 'react';

// Define the types for the component's props
interface SideBarProps {
  currentPage: string;
  onNavigate: (page: 'About' | 'Skin Cancer' | 'Diabetic Retinopathy') => void;
  isOpen: boolean;
  setIsOpen: (isOpen: boolean) => void;
}

// An object to hold navigation item details
const navItems = {
  'About': { icon: <path strokeLinecap="round" strokeLinejoin="round" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" /> },
  'Skin Cancer': { icon: <path strokeLinecap="round" strokeLinejoin="round" d="M3.172 5.172a4 4 0 015.656 0L10 6.343l1.172-1.171a4 4 0 115.656 5.656L10 17.657l-6.828-6.829a4 4 0 010-5.656z" /> },
  'Diabetic Retinopathy': { icon: (
    <>
      <path fillRule="evenodd" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" clipRule="evenodd" />
      <path fillRule="evenodd" d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" clipRule="evenodd" />
    </>
  )}};


const SideBar: React.FC<SideBarProps> = ({ currentPage, onNavigate, isOpen, setIsOpen }) => {
  return (
    <>
      {/* --- Main Sidebar Container --- */}
      <aside className={`fixed top-0 left-0 z-40 w-64 h-screen bg-gray-800 border-r border-gray-700 shadow-xl
        transform ${isOpen ? 'translate-x-0' : '-translate-x-full'} 
        transition-transform duration-300 ease-in-out font-sans`}>
        <div className="p-4 border-b border-gray-700">
          <h2 className="text-2xl font-bold text-white">Disease Detection</h2>
          <p className="text-sm text-gray-400">AI-Powered Analysis</p>
        </div>
        <nav className="mt-4">
          <ul>
            {Object.keys(navItems).map((item) => {
              const pageName = item as keyof typeof navItems;
              const isActive = currentPage === pageName;
              return (
                <li key={item} className="px-2">
                  <button
                    onClick={() => onNavigate(pageName)}
                    className={`flex items-center w-full p-3 my-1 rounded-md text-left transition-colors
                      ${isActive 
                        ? 'bg-indigo-600 text-white shadow-md' 
                        : 'text-gray-300 hover:bg-gray-700 hover:text-white'
                      }`}
                  >
                    <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6 mr-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                        {navItems[pageName].icon}
                    </svg>
                    <span className="font-medium">{item}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>
      </aside>

      {/* --- Toggle Button --- */}
      <button 
        onClick={() => setIsOpen(!isOpen)} 
        className={`fixed top-4 z-50 p-2 bg-gray-800 text-white rounded-r-lg shadow-lg
          transform ${isOpen ? 'translate-x-64' : 'translate-x-0'} 
          transition-transform duration-300 ease-in-out hover:bg-indigo-600`}
        aria-label="Toggle sidebar"
      >
        <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
          {isOpen 
            ? <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" /> // Close Icon
            : <path strokeLinecap="round" strokeLinejoin="round" d="M4 6h16M4 12h16M4 18h16" /> // Menu Icon
          }
        </svg>
      </button>

      {/* --- Overlay for Mobile/Small Screens --- */}
      {isOpen && (
        <div 
          onClick={() => setIsOpen(false)}
          className="fixed inset-0 bg-black opacity-50 z-30 lg:hidden"
        ></div>
      )}
    </>
  );
};

export default SideBar;

